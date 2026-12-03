"""The renderer: beds on measured bar grids, joined end to end, with vocal hooks and chopped parts on top.

Three buses are summed and mastered: the bed (every record in the cue, levelled, joined), chops (hooks, phrases,
16-step parts) and fx (throws, washes, sub drops). Chops are additive overlays: a bed is never gated or ducked for a
vocal. Bed edits happen only at joins, and in the plan's HOLDS, FILLS and TAPE patches.

Joins (CUE[i]["join"] = (kind, word, {options})):
  seamless  the incoming record's drum stem (HPF 150 Hz) rises under the outgoing one for OVERLAP_BARS; the outgoing
            sub thins over its last two bars; when tempos differ the outgoing glides beat by beat to the new tempo over
            RAMP_BARS (rubberband time map, pitch kept); the incoming lands on its drop. No silence, no riser.
  blend     same tempo, L bars: incoming HPF 400 Hz and -4 dB until its drop, outgoing mids dipped.
  splice    same record, a phrase-aligned one-beat equal-power edit (`word="downlift"` adds a wash and downlifter).
  slam      same-tempo hard swap: outgoing thins over 2 bars, its last beat thrown into a reverb wash.
  wash      outgoing runs down through its own breakdown into a long reverb.
  fx_full / fx_short  sweep, stutter of a hook word, one beat of silence filled by its throw, a pumped drop.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile

import numpy as np
import pyloudnorm as pyln

from . import dsp
from .project import Mix

SR = dsp.SR


def mmss(t: float) -> str:
    return f"{int(t // 60):02d}:{t % 60:05.2f}"


def jopt(join) -> dict:
    return join[2] if len(join) > 2 else {}


class Engine:
    def __init__(self, mix: Mix):
        self.mix = mix
        s = mix.settings
        self.S = s
        self.G = mix.load("prep/grids.json")
        self.CUE = mix.plan["CUE"]
        missing = [c["t"] for c in self.CUE if c["t"] not in self.G]
        if missing:
            raise RuntimeError(f"beds not prepared yet: {missing} (run `fableton-engine beds`)")
        self.FILES = {n: mix.p("prep", f"{n}.wav") for n in self.G}
        self.BEDDRUMS = {n: mix.p("prep", f"{n}_drums.wav") for n in self.G}
        self.FXM = mix.load("prep/fx/fx.json")
        self.SRCS = {k: (mix.p("prep", "fx", f"{k}.wav"), 0.0, v["len"]) for k, v in self.FXM.items()}
        self.SLICES = mix.load("prep/fx/slices.json")
        self.CHOPS = mix.plan.get("CHOPS", [])
        self.PATTERNS = mix.plan.get("PATTERNS", [])
        self.PICK = mix.plan.get("PICK", {})
        self.HOLDS = mix.plan.get("HOLDS", {})
        self.FILLS = mix.plan.get("FILLS", {})
        self.TAPE = mix.plan.get("TAPE", {})
        self.BED_LEAD = mix.plan.get("BED_LEAD", {})
        self.PERC = mix.plan.get("PERC", [])
        trim = mix.plan.get("TRIM", {})
        eq = mix.plan.get("EQ", {})
        self.SEG_TRIM = {n: (trim.get(n, 0.0), eq.get(n, [])) for n in self.G}
        self.RAMP_BARS = s["RAMP_BARS"]
        self.OVERLAP_BARS = s["OVERLAP_BARS"]
        self._cache: dict = {}
        self._lagfit: dict = {}
        self._clip: dict = {}
        self.CHOP_EDGES: list = []
        self.PAT_HITS: list = []

    # ---------------- grid helpers ----------------
    def bar_t(self, n, bar):
        return self.G[n]["first_downbeat"] + (bar - 1) * 4 * self.G[n]["beat"]

    def bidx(self, n, bar, beat):
        g = self.G[n]
        return int((g["first_downbeat"] + ((bar - 1) * 4 + beat - 1) * g["beat"]) * SR)

    def track(self, n):
        if n not in self._cache:
            self._cache[n] = dsp.load(self.FILES[n])
        return self._cache[n]

    @staticmethod
    def lufs(x):
        try:
            return pyln.Meter(SR).integrated_loudness(x.astype(np.float64))
        except ValueError:
            return -70.0

    def sweep(self, x, f0, f1):
        cap = self.S.get("SWEEP_CAP_HZ")
        return dsp.sweep_hpf(x, f0, min(f1, cap) if cap else f1)

    # ---------------- build ----------------
    def build(self):
        log, segs, t_glob = [], [], 0.0
        gains = {}
        for i, c in enumerate(self.CUE):
            n = c["t"]
            beat = self.G[n]["beat"]
            x = self.track(n)
            ta = self.bar_t(n, c["a"])
            tb = self.bar_t(n, c["b"]) if c["b"] else len(x) / SR
            join = c.get("join", ("start", None))
            start = t_glob
            if join[0] == "blend":
                prev = segs[-1]
                start = prev["end"] - join[1] * 4 * self.G[prev["t"]]["beat"]
                if abs(self.G[prev["t"]]["beat"] - beat) / beat >= 0.003:
                    raise ValueError(f"blend needs matching tempos: {prev['t']} -> {n}")
            pre = 0.5 * beat if join[0] == "splice" else (0.025 if join[0] not in ("blend", "start") else 0.0)
            nxt_join = self.CUE[i + 1].get("join", ("start",))[0] if i + 1 < len(self.CUE) else "end"
            tail = 0.5 * beat + 0.05 if nxt_join == "splice" else (beat + 0.05 if nxt_join == "seamless" else 0.05)
            seg = x[max(0, int((ta - pre) * SR)): int((tb + tail) * SR)].copy()
            warp_d, beat_in = 0.0, None
            if nxt_join == "seamless":
                beat_in = self.G[self.CUE[i + 1]["t"]]["beat"]
                if abs(beat_in - beat) / beat > 0.004:
                    seg, warp_d = self.warp_tail(seg, ta - pre, tb, beat, beat_in)
            if n not in gains:  # one gain per record, so a spliced record keeps its level
                gains[n] = self.S["TARGET_LUFS_BED"] - self.lufs(x[int(ta * SR):int(tb * SR)])
            g = gains[n] + self.SEG_TRIM[n][0]
            for f0, gd, q in self.SEG_TRIM[n][1]:
                seg = dsp.peq(seg, f0, gd, q)
            seg *= dsp.gain(g)
            s = dict(t=n, a=c["a"], b=c["b"], start=start - pre, ta=ta - pre, end=start + (tb - ta) + warp_d, x=seg,
                     gain=g, join=join, beat=beat, raw=c.get("raw", False), pre=pre, outro=c.get("outro", False),
                     warped=warp_d != 0.0, beat_out_end=beat_in if warp_d else beat)
            segs.append(s)
            t_glob = s["end"]
            log.append(f"{i + 1:2d}. {n:16s} bars {c['a']:>3}-{c['b'] or 'end'}  in@{mmss(start)}  {join[0]:9s} "
                       f"{self.G[n]['bpm']:.2f} bpm  gain {g:+.1f} dB")
        return segs, log

    def warp_tail(self, seg, seg_t0, tb, beat_out, beat_in):
        """Glide the last 2*RAMP_BARS bars from this record's tempo to the next one's: RAMP_BARS bars ramp beat by
        beat, then RAMP_BARS bars sit at the new tempo. Pitch kept (rubberband R3 time map). Returns the new audio and
        the change in its length (s)."""
        import soundfile as sf

        nb = 4 * 2 * self.RAMP_BARS
        t0 = tb - nb * beat_out
        i0, i1 = int(round((t0 - seg_t0) * SR)), int(round((tb - seg_t0) * SR))
        src = seg[i0:i1]
        rows, tgt = [], 0.0
        for k in range(nb + 1):
            rows.append((int(round(k * beat_out * SR)), int(round(tgt * SR))))
            if k < nb:
                f = min(1.0, (k + 0.5) / (4 * self.RAMP_BARS))
                tgt += beat_out + (beat_in - beat_out) * f
        rows[-1] = (len(src), rows[-1][1])
        with tempfile.TemporaryDirectory() as td:
            fi, fo, fm = (os.path.join(td, x) for x in ("in.wav", "out.wav", "map.txt"))
            sf.write(fi, src, SR, subtype="FLOAT")
            open(fm, "w").write("\n".join(f"{a} {b}" for a, b in rows) + "\n")
            subprocess.run(["rubberband", "-q", "-3", "-M", fm, "-t", f"{rows[-1][1] / len(src):.8f}", fi, fo],
                           check=True, capture_output=True)
            out = sf.read(fo, dtype="float32")[0]
        out = out[: rows[-1][1]] if len(out) >= rows[-1][1] else np.pad(out, ((0, rows[-1][1] - len(out)), (0, 0)))
        k = int(0.01 * SR)  # 10 ms equal-power seam into the warped part
        out[:k] = out[:k] * np.sin(np.linspace(0, np.pi / 2, k))[:, None] + src[:k] * np.cos(np.linspace(0, np.pi / 2, k))[:, None]
        new = np.concatenate([seg[:i0], out, seg[i1:]]).astype(np.float32)
        return new, (len(out) - len(src)) / SR

    def seg_at(self, segs, n, bar):
        for s in segs:
            if s["t"] == n and bar >= s["a"] and (s["b"] is None or bar < s["b"] + 1e-9):
                return s
        raise KeyError(f"{n} bar {bar} is not in the cue")

    def gtime(self, segs, n, bar, beat=1.0):
        s = self.seg_at(segs, n, bar)
        if s.get("warped") and s["b"] and bar >= s["b"] - self.RAMP_BARS:  # the constant new-tempo part of a glide
            bo = s["beat_out_end"]
            return s["end"] - (s["b"] - bar) * 4 * bo + (beat - 1) * bo
        return s["start"] + (self.bar_t(n, bar) - s["ta"]) + (beat - 1) * s["beat"]

    def beat_time(self, segs, n, bar, beat=1.0):
        """Mix time of any bar/beat of a bed, following the beat-by-beat tempo glide."""
        s = self.seg_at(segs, n, bar)
        g = self.G[n]
        src = self.bar_t(n, bar) + (beat - 1) * g["beat"]
        if not s.get("warped"):
            return s["start"] + (src - s["ta"])
        bo, bi = g["beat"], s["beat_out_end"]
        nb = 4 * 2 * self.RAMP_BARS
        t0w = self.bar_t(n, s["b"]) - nb * bo
        if src <= t0w:
            return s["start"] + (src - s["ta"])
        k = (src - t0w) / bo
        kk = int(np.floor(k))
        L = lambda j: bo + (bi - bo) * min(1.0, (j + 0.5) / (4 * self.RAMP_BARS))  # noqa: E731
        return s["start"] + (t0w - s["ta"]) + sum(L(j) for j in range(kk)) + (k - kk) * L(kk)

    def local_beat(self, segs, n, bar):
        s = self.seg_at(segs, n, bar)
        if s.get("warped") and s["b"] and bar >= s["b"] - self.RAMP_BARS:
            return s["beat_out_end"]
        return s["beat"]

    # ---------------- vocal material ----------------
    @staticmethod
    def stretch(x, ratio):
        """rubberband R3 time-stretch (pitch kept) for short vocal phrases."""
        import soundfile as sf

        if abs(ratio - 1) < 0.002:
            return x
        with tempfile.TemporaryDirectory() as td:
            fi, fo = os.path.join(td, "i.wav"), os.path.join(td, "o.wav")
            sf.write(fi, x, SR, subtype="FLOAT")
            subprocess.run(["rubberband", "-q", "-3", "-t", f"{ratio:.6f}", fi, fo], check=True, capture_output=True)
            return sf.read(fo, dtype="float32")[0]

    @staticmethod
    def chop_eq(x, hp=250):
        """Every chop: HPF 180-300 Hz, a little 1.2 kHz presence, 3.5 kHz softened (chops read harsh at 2-4 kHz)."""
        return dsp.peq(dsp.peq(dsp.hpf(x, hp), 1200, 1.5, 0.8), 3500, -2.5, 1.0)

    def phrase_audio(self, name, anchor, src_bpm, beat_target, fin=0.006, fout=0.03):
        """A whole phrase stretched so its own beat matches the bed's; returns (audio, pre-roll s to the anchor)."""
        f, a, e = self.SRCS[name]
        x = dsp.load(f, a, e - a)
        ratio = beat_target / (60 / src_bpm)
        y = dsp.fades(self.chop_eq(self.stretch(x, ratio), 200), fin, fout)
        return y, (anchor - a) * ratio

    def chop_audio(self, name, hi=None, hp=250, presence=0.0):
        f, s, e = self.SRCS[name]
        e = hi if hi is not None else e
        x = dsp.load(f, max(0.0, s - 0.06), (e - s) + 0.14)
        env = np.abs(x.mean(1))
        k = int(0.005 * SR)
        fr = np.array([env[i:i + k].max() for i in range(0, min(len(env) - k, int(0.12 * SR)), k)] or [0.0])
        on = int(np.argmax(fr > 0.2 * env.max())) * k  # snap the start to the real onset
        x = x[max(0, on - int(0.004 * SR)):][: int((e - s + 0.06) * SR)]
        y = self.chop_eq(x, hp)
        if presence:
            y = dsp.peq(y, 2500, presence, 0.9)
        return dsp.fades(y, 0.003, 0.015)

    @staticmethod
    def mangle(x, steps):
        """Monster a chop: pitch shift, light crush, tanh saturation, band-limited."""
        import librosa

        y = np.stack([librosa.effects.pitch_shift(x[:, c], sr=SR, n_steps=steps) for c in range(2)], 1).astype(np.float32)
        y = 0.7 * y + 0.3 * dsp.bitcrush(y, 8, 3)
        pk = float(np.abs(y).max()) or 1.0
        y = (np.tanh(2.5 * y / pk) * pk / np.tanh(2.5)).astype(np.float32)
        y = dsp.peq(dsp.hpf(y, 300), 2500, 3.0, 0.9)
        return dsp.fades(dsp.lpf(y, 7000), 0.004, 0.02)

    def place(self, buf, x, t, edge=True):
        if edge:
            self.CHOP_EDGES.extend([t, t + len(x) / SR])
        i = int(round(t * SR))
        if i < 0:
            x, i = x[-i:], 0
        n = min(len(x), len(buf) - i)
        if n > 0:
            buf[i:i + n] += x[:n]

    @staticmethod
    def local_rms(bed, t, span=2.0):
        return dsp.rms(bed[max(0, int(t * SR)):int((t + span) * SR)])

    @staticmethod
    def level_to(x, target_rms):
        act = x[np.abs(x.mean(1)) > 0.05 * np.abs(x).max()]
        return x * (target_rms / max(dsp.rms(act) if len(act) else dsp.rms(x), 1e-9))

    @staticmethod
    def throw_with_verb(w, beat, repeats=5, fb=0.5, verb=0.35):
        """Dotted-eighth throw plus a reverb wash so the tail fills the space."""
        d = dsp.delay_throw(w, beat, repeats=repeats, fb=fb)
        r = dsp.reverb(d, decay=1.6) * verb
        out = np.zeros((max(len(d), len(r)), 2), np.float32)
        out[:len(d)] += d
        out[:len(r)] += r
        return out

    @staticmethod
    def stutter(word, t_end, beat, plan=((4, 1.0), (4, 0.5), (4, 0.25), (4, 0.125)), rise=7.0, hp_to=800):
        """Shrinking stutter ending exactly at t_end; pitch rises to +rise semitones and the HPF climbs."""
        hits = []
        t = t_end - sum(c * l for c, l in plan) * beat
        n_all = sum(c for c, _ in plan)
        k = 0
        for c, l in plan:
            for _ in range(c):
                frac = k / max(1, n_all - 1)
                w = dsp.varispeed(word, rise * 100 * frac) if frac > 0 else word
                slot = int(l * beat * SR)
                w = dsp.hpf(w[:max(slot - int(0.004 * SR), int(0.02 * SR))], 250 + (hp_to - 250) * frac, 2)
                w = dsp.fades(w, 0.004, min(0.012, max(0.006, l * beat / 5)))
                hits.append((t, w))
                t += l * beat
                k += 1
        return hits

    # ---------------- bed patches (applied before the build) ----------------
    @staticmethod
    def xfade_to(x, y, i0, i1, ms=10.0):
        k = int(ms / 1000 * SR)
        out = x.copy()
        w = np.ones(i1 - i0, np.float32)
        w[:k] = np.sin(np.pi / 2 * np.linspace(0, 1, k))
        w[-k:] = np.cos(np.pi / 2 * np.linspace(0, 1, k))
        out[i0:i1] = x[i0:i1] * np.sqrt(1 - w ** 2)[:, None] + y[i0:i1] * w[:, None]
        return out

    def holds(self):
        """Native stops and thin beats replaced by the same beats from a full bar of the same record, so the energy
        never dies. HOLDS[bed] = [(dest bar, dest beat, source bar, source beat, beats), ...]."""
        for n, rows in self.HOLDS.items():
            src = self.track(n)
            x = src.copy()
            for db_, dbt, sb, sbt, nb in rows:
                i0, j0 = self.bidx(n, db_, dbt), self.bidx(n, sb, sbt)
                L = int(nb * self.G[n]["beat"] * SR)
                y = x.copy()
                y[i0:i0 + L] = src[j0:j0 + L]
                x = self.xfade_to(x, y, i0, i0 + L)
            self._cache[n] = x

    def fills(self):
        """Rising grain fills: the first 16th of a beat repeated four times across it, +60 cents per repeat.
        FILLS[bed] = [(bar, beat), ...]."""
        for n, rows in self.FILLS.items():
            x = self.track(n).copy()
            for bar, beat in rows:
                i0 = self.bidx(n, bar, beat)
                s16 = int(self.G[n]["beat"] / 4 * SR)
                grain = x[i0:i0 + s16].copy()
                out = np.zeros((4 * s16, 2), np.float32)
                for k in range(4):
                    w = dsp.fades(dsp.varispeed(grain, 60 * k)[:s16], 0.002, 0.008)
                    out[k * s16:k * s16 + len(w)] += w
                y = x.copy()
                y[i0:i0 + 4 * s16] = out
                x = self.xfade_to(x, y, i0, i0 + 4 * s16, ms=4.0)
            self._cache[n] = x

    @staticmethod
    def tape_stop(x, n_out):
        rate = (1 - np.linspace(0, 1, n_out)) ** 1.6
        pos = np.clip(np.cumsum(rate), 0, len(x) - 2)
        return np.stack([np.interp(pos, np.arange(len(x)), x[:, c]) for c in range(2)], 1).astype(np.float32)

    def tapes(self):
        """A tape stop on a bed's last beat before a big tempo jump: TAPE = {bed: end bar (exclusive)}."""
        for n, bar_end in self.TAPE.items():
            e = self.track(n).copy()
            b = self.G[n]["beat"]
            t_end = self.bar_t(n, bar_end)
            i0, i1 = int((t_end - b) * SR), int(t_end * SR)
            ts = self.tape_stop(e[i0:i0 + int(1.2 * b * SR)], i1 - i0)
            k = int(0.006 * SR)
            ts[:k] = ts[:k] * np.linspace(0, 1, k)[:, None] + e[i0:i0 + k] * np.linspace(1, 0, k)[:, None]
            ts[-int(0.02 * SR):] *= np.linspace(1, 0, int(0.02 * SR))[:, None]
            e[i0:i1] = ts
            e[i1:i1 + int(0.5 * SR)] = 0
            self._cache[n] = e

    # ---------------- joins ----------------
    def seamless_in(self, s, bed, chops):
        """The incoming record's own drums (HPF 150 Hz so kicks don't double) ride under the outgoing record for
        OVERLAP_BARS, rising from -18 to -5 dB; the full record lands on its drop."""
        n, beat = s["t"], s["beat"]
        L = self.OVERLAP_BARS * 4 * beat
        d0 = s["start"] + s["pre"]
        src_end = self.bar_t(n, s["a"])
        if os.path.exists(self.BEDDRUMS.get(n, "")):
            dr = dsp.hpf(dsp.load(self.BEDDRUMS[n], max(0.0, src_end - L), L), 150)
        else:  # no drum stem: only the record's top end
            dr = dsp.hpf(dsp.load(self.FILES[n], max(0.0, src_end - L), L), 2500)
        dr = dr * dsp.gain(s["gain"])
        u = np.linspace(0, 1, len(dr))
        ramp = dsp.gain(-18) + (dsp.gain(-5) - dsp.gain(-18)) * np.sin(np.pi / 2 * u) ** 2
        dr = dsp.fades(dr * ramp[:, None].astype(np.float32), 0.01, 0.03)
        self.place(bed, dr, d0 - len(dr) / SR, edge=False)
        w = jopt(s["join"]).get("line")
        if w:  # one spoken line over the last bar before the drop, its echoes ringing into the drop
            v = self.level_to(self.chop_audio(w), self.local_rms(bed, d0 - 4 * beat, 2.0) * dsp.gain(-self.S["LEAD_DB_UNDER_BED"]))
            self.place(chops, v, d0 - len(v) / SR - 0.05)
            self.place(chops, dsp.lpf(dsp.echoes_only(v, beat, repeats=3, fb=0.4), 8000, 2), d0 - len(v) / SR - 0.05)

    @staticmethod
    def pump_env(t, beat, depth_db):
        ph = (t % beat) / beat
        g = np.ones_like(ph)
        a = ph >= 0.03
        g[a] = 1 - (1 - dsp.gain(-depth_db)) * np.exp(-(ph[a] - 0.03) / 0.22)
        return g.astype(np.float32)

    @staticmethod
    def sub_drop(beat, level):
        """Sine sub-drop 70 -> 35 Hz over one beat: weight on the drop downbeat."""
        n = int(beat * SR)
        t = np.arange(n) / SR
        f = 70 * (35 / 70) ** (t / beat)
        y = (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / (0.45 * beat)) * level).astype(np.float32)
        return dsp.fades(np.stack([y, y], 1), 0.002, 0.03)

    def drop_out(self, x, env, s, join, fxbus, chops, events, intentional, nbeat=None):
        """Drop template on the outgoing record: HPF sweep with make-up gain (8 bars full / 4 short), a faint noise
        lift on full drops, a shrinking stutter of the join word, then one beat of silence filled only by the word's
        throw and wash, then the next record's pumped drop."""
        full = join[0] == "fx_full"
        word = join[1]
        beat = s["beat"]
        nbeat = nbeat or beat
        barlen = 4 * beat
        nb = 8 if full else 4
        t0, tsil = s["end"] - nb * barlen, s["end"] - beat
        i0, isil, iend = (int((t - s["start"]) * SR) for t in (t0, tsil, s["end"]))
        x = x.copy()
        region = self.sweep(x[i0:isil], 20, jopt(join).get("sweep_to", 180 if full else 140))
        region *= np.linspace(1.0, dsp.gain(1.5 if full else 1.0), len(region))[:, None]
        region = dsp.peq(region, 4000, -2.0 if full else -1.0, 0.8)
        k = np.clip(np.linspace(-1, 1, len(region)), 0, 1)[:, None]
        x[i0:isil] = region * (1 - k) + dsp.lpf(region, 11000, 2) * k
        if full and jopt(join).get("crush"):
            c0 = int((s["end"] - 2 * barlen - s["start"]) * SR)
            seg = x[c0:isil]
            wet = np.linspace(0, 0.10, len(seg))[:, None]
            x[c0:isil] = seg * (1 - wet) + dsp.bitcrush(seg, 8, 4) * wet
        if full:
            r = dsp.noise_riser(isil - i0)
            r = r * (dsp.rms(x[i0:isil]) / max(dsp.rms(r[-int(barlen * SR):]), 1e-9)) * dsp.gain(jopt(join).get("riser_db", -23))
            self.place(fxbus, dsp.fades(dsp.lpf(r, 8000, 2), 0.003, 0.012), t0, edge=False)
        f = int(0.010 * SR)
        env[isil - f:isil] *= np.linspace(1, 0, f)
        env[isil:iend] = 0
        intentional.append((tsil, s["end"]))
        lvl = dsp.rms(x[i0:isil]) * dsp.gain(-self.S["LEAD_DB_UNDER_BED"] - self.S["CHOP_DB_UNDER_LEAD"]
                                             + self.S["STUTTER_DB"] + jopt(join).get("stutter_db", 0.0))
        if word:
            w = self.level_to(self.chop_audio(word), lvl)
            for t, h in self.stutter(w, tsil, beat):
                self.place(chops, dsp.lpf(dsp.peq(dsp.peq(h, 5000, -3.0, 1.0), 3500, -4.0, 1.0), 6000, 2), t)
            tail = self.throw_with_verb(w, nbeat, repeats=6, fb=0.6, verb=0.9)
            tail[: len(w)] -= w
            self.place(chops, dsp.lpf(tail, 8000, 2) * dsp.gain(6.0), tsil - 0.5 * beat)
            events.append(f"{mmss(tsil)} stutter+throw '{word}' into the silence, {s['t']} -> next drop")
        else:
            tail = x[isil - int(beat / 2 * SR):isil]
            thr = self.throw_with_verb(dsp.hpf(tail, 400) * 0.8, nbeat, repeats=jopt(join).get("throw_repeats", 6), fb=0.6, verb=0.4)
            thr[: len(tail)] -= dsp.hpf(tail, 400) * 0.8
            self.place(fxbus, dsp.lpf(thr, 8000, 2), tsil - len(tail) / SR, edge=False)
        return x, env

    def slam_out(self, x, s, fxbus, opts=None):
        """Same-tempo hard swap: the outgoing record's last beat is thrown into a reverb wash."""
        if (opts or {}).get("no_throw"):
            return x
        beat = s["beat"]
        i1 = int((s["end"] - s["start"]) * SR)
        tail = dsp.hpf(x[i1 - int(beat * SR):i1], 300) * 0.8
        d = dsp.delay_throw(tail, beat, repeats=3, fb=0.45, frac=2.0)
        thr = d + dsp.reverb(d, decay=2.2)[: len(d)] * 0.7
        thr[: len(tail)] -= tail
        self.place(fxbus, dsp.lpf(thr, 9000, 2), s["end"] - len(tail) / SR, edge=False)
        return x

    def wash_out(self, x, s, fxbus):
        beat = s["beat"]
        i1 = int((s["end"] - s["start"]) * SR)
        tail = dsp.hpf(x[i1 - int(2 * beat * SR):i1], 400)
        self.place(fxbus, dsp.reverb(tail, decay=1.8) * 0.6, s["end"] - 2 * beat, edge=False)

    # ---------------- render ----------------
    def render(self):
        self.holds()
        self.fills()
        self.tapes()
        segs, log = self.build()
        N = int((segs[-1]["end"] + 6.0) * SR)
        bed = np.zeros((N, 2), np.float32)
        chops = np.zeros((N, 2), np.float32)
        fxbus = np.zeros((N, 2), np.float32)
        joins, intentional, events = [], [], []

        for k, s in enumerate(segs):
            x = s["x"]
            n = len(x)
            tt = np.arange(n) / SR + s["start"]
            env = np.ones(n, np.float32)
            nxt = segs[k + 1] if k + 1 < len(segs) else None
            barlen = 4 * s["beat"]
            if s["join"][0] == "blend":
                L = s["join"][1] * barlen
                env *= np.sin(np.pi / 2 * np.clip((tt - s["start"]) / (L / 2), 0, 1))
                w = np.clip((tt - (s["start"] + L - s["beat"])) / s["beat"], 0, 1)[:, None]
                x = dsp.hpf(x, 400) * dsp.gain(-4) * (1 - w) + x * w
                joins.append(("blend in", s["start"], s["t"]))
            if s["join"][0] == "splice":
                env *= np.sin(np.pi / 2 * np.clip((tt - s["start"]) / s["beat"], 0, 1)).astype(np.float32)
                joins.append(("splice", s["start"] + s["pre"], f"{s['t']} bar {s['a']}"))
                if s["join"][1] == "downlift":
                    prev = segs[k - 1]
                    j1 = int((prev["end"] - prev["start"]) * SR)
                    tail = dsp.hpf(prev["x"][j1 - int(2 * prev["beat"] * SR):j1], 250)
                    self.place(fxbus, dsp.reverb(tail, decay=2.5) * 0.5, prev["end"] - 2 * prev["beat"], edge=False)
                    dl = dsp.noise_riser(int(4 * s["beat"] * SR))[::-1].copy()
                    dl = dl * (dsp.rms(tail) / max(dsp.rms(dl[: int(s["beat"] * SR)]), 1e-9)) * dsp.gain(-10)
                    self.place(fxbus, dsp.fades(dsp.lpf(dl, 9000, 2), 0.004, 0.05), s["start"] + s["pre"], edge=False)
            if nxt is not None and nxt["join"][0] == "blend":
                L = nxt["join"][1] * barlen
                u = np.clip((tt - (s["end"] - L)) / barlen, 0, 1)[:, None]
                x = x * (1 - u) + dsp.peq(x, 900, -3.0, 0.7) * u
                w = np.clip((tt - (s["end"] - s["beat"])) / s["beat"], 0, 1)[:, None]
                x = x * (1 - w) + dsp.hpf(x, 300) * w
                env *= np.cos(np.pi / 2 * np.clip((tt - (s["end"] - barlen)) / barlen, 0, 1))
            elif nxt is not None and nxt["join"][0].startswith("fx"):
                x, env = self.drop_out(x, env, s, nxt["join"], fxbus, chops, events, intentional, nbeat=nxt["beat"])
                joins.append(("fx", s["end"], f"{s['t']} -> {nxt['t']}"))
            elif nxt is not None and nxt["join"][0] == "seamless":
                bl = 4 * s["beat_out_end"]
                j0 = int((s["end"] - 2 * bl - s["start"]) * SR)
                j1 = int((s["end"] - s["start"]) * SR)
                x = x.copy()
                x[j0:j1] = self.sweep(x[j0:j1], 20, 110)
                x[j1:] = dsp.hpf(x[j1:], 150)
                joins.append(("seamless", s["end"], f"{s['t']} -> {nxt['t']}"))
                events.append(f"{mmss(s['end'] - self.OVERLAP_BARS * 4 * nxt['beat'])} seamless: {nxt['t']} drums under {s['t']}"
                              + (f", tempo glides {60 / s['beat']:.1f} -> {60 / nxt['beat']:.1f} BPM" if s["warped"] else "")
                              + f", {nxt['t']} takes over on its drop at {mmss(s['end'])}")
            elif nxt is not None and nxt["join"][0] == "slam":
                x = self.slam_out(x, s, fxbus, jopt(nxt["join"]))
                joins.append(("slam", s["end"], f"{s['t']} -> {nxt['t']}"))
            elif nxt is not None and nxt["join"][0] == "wash":
                self.wash_out(x, s, fxbus)
                joins.append(("wash", s["end"], f"{s['t']} -> {nxt['t']}"))
            if nxt is not None and nxt["join"][0] == "seamless":
                env *= np.cos(np.pi / 2 * np.clip((tt - s["end"]) / s["beat_out_end"], 0, 1)).astype(np.float32)
            elif nxt is not None and nxt["join"][0] == "splice":
                hb = 0.5 * s["beat"]
                env *= np.cos(np.pi / 2 * np.clip((tt - (s["end"] - hb)) / (2 * hb), 0, 1)).astype(np.float32)
            elif nxt is not None:
                env *= np.cos(np.pi / 2 * np.clip((tt - s["end"]) / 0.05, 0, 1)).astype(np.float32)
            if self.CUE[k].get("intro_fade"):
                env *= np.sin(np.pi / 2 * np.clip((tt - s["start"]) / (2 * s["beat"]), 0, 1)).astype(np.float32)
            if s["join"][0] == "seamless":
                env *= np.sin(np.pi / 2 * np.clip((tt - s["start"]) / 0.03, 0, 1)).astype(np.float32)
                self.seamless_in(s, bed, chops)
            if s["join"][0].startswith("fx") or s["join"][0] in ("slam", "wash"):
                env *= np.sin(np.pi / 2 * np.clip((tt - s["start"]) / 0.025, 0, 1)).astype(np.float32)
                if (s["join"][0].startswith("fx") or s["join"][0] == "slam") and not s["raw"]:
                    self.place(fxbus, self.sub_drop(s["beat"], dsp.rms(x[: int(4 * barlen * SR)]) * 0.6), s["start"] + s["pre"], edge=False)
                if not s["raw"] and s["join"][0] != "wash":
                    bars, depth = {"fx_full": (8, 3.0), "fx_short": (4, 3.0), "slam": (2, 2.0)}[s["join"][0]]
                    d0 = s["start"] + s["pre"]
                    pz = (tt >= d0) & (tt < d0 + bars * barlen)
                    env[pz] *= self.pump_env(tt[pz] - d0, s["beat"], depth)
            if s.get("outro"):  # the closer ends on bar b: a one-bar fade, its last bar blooming into a long reverb
                env *= np.cos(np.pi / 2 * np.clip((tt - (s["end"] - barlen)) / barlen, 0, 1)).astype(np.float32)
                j1 = int((s["end"] - s["start"]) * SR)
                self.place(fxbus, dsp.reverb(dsp.hpf(x[j1 - int(barlen * SR):j1], 200), decay=4.0) * 0.45, s["end"] - barlen, edge=False)
                events.append(f"{mmss(s['end'])} end: {s['t']} fades over its last bar into a 4 s reverb tail")
            self.place(bed, x * env[:, None], s["start"], edge=False)

        self.chop_events(segs, bed, chops, events)
        self.perc(segs, bed, fxbus, events)
        pat = np.zeros_like(chops)
        self.patterns(segs, bed, pat)
        for row in self.PATTERNS:
            events.append(f"{mmss(self.beat_time(segs, row[0], row[1]))} pattern    {row[3]} over {row[0]} bars {row[1]}-{row[2]}")
        chops = chops + pat
        mix = bed + chops + fxbus
        ref = np.zeros_like(bed)
        for s_ in segs:
            self.place(ref, s_["x"], s_["start"], edge=False)
        return segs, log, mix, bed, chops, joins, intentional, events, ref

    def chop_events(self, segs, bed, chops, events):
        """CHOPS = [(bed, bar, beat, kind, hook, {options}), ...]; kinds phrase, stab, throw, mangle.
        phrase options: src_bpm (stretch the hook's own tempo to the bed's; omit for a spoken line), db (vs the bed's
        local level), fin / fout, presence (dB at 2.5 kHz), ramp_db (start, end), throw (echo the tail)."""
        for (n, bar, beat, kind, src, extra) in self.CHOPS:
            s = self.seg_at(segs, n, bar)
            t = self.gtime(segs, n, bar, beat)
            lvl = self.local_rms(bed, t) * dsp.gain(-self.S["LEAD_DB_UNDER_BED"] - self.S["CHOP_DB_UNDER_LEAD"] + extra.get("db", 0.0))
            anchor = extra.get("anchor", self.FXM.get(src, {}).get("anchor", 0.0))
            if kind in ("stab", "throw"):
                w = self.level_to(self.chop_audio(src, hi=extra.get("end"), hp=extra.get("hp", 250), presence=extra.get("presence", 0.0)), lvl)
                self.place(chops, self.throw_with_verb(w, s["beat"]) if kind == "throw" else w, t)
            elif kind == "phrase":
                bt = self.local_beat(segs, n, bar)
                src_bpm = extra.get("src_bpm") or 60 / bt  # no src_bpm: a spoken line, not stretched
                y, pre = self.phrase_audio(src, anchor, src_bpm, bt, fin=extra.get("fin", 0.006), fout=extra.get("fout", 0.03))
                y = self.level_to(y, self.local_rms(bed, t, 4.0) * dsp.gain(-3.0 + extra.get("db", 0.0)))
                if extra.get("presence"):
                    y = dsp.peq(y, 2500, extra["presence"], 0.9)
                if extra.get("ramp_db"):
                    r0, r1 = extra["ramp_db"]
                    y = y * (10 ** (np.linspace(r0, r1, len(y)) / 20)).astype(np.float32)[:, None]
                self.place(chops, y, t - pre)
                if extra.get("throw"):
                    tail = y[-int(0.55 * SR):]
                    self.place(chops, dsp.lpf(self.throw_with_verb(tail, bt, repeats=4, fb=0.45, verb=0.3), 7000, 2)[len(tail):] * 0.8,
                               t - pre + len(y) / SR)
            elif kind == "mangle":
                t1 = self.gtime(segs, n, bar + 2)
                self.place(chops, self.level_to(self.mangle(self.chop_audio(src), extra["steps"]), lvl * dsp.gain(4.0)), t)
                wd = self.level_to(self.mangle(self.chop_audio(extra["word"]), extra["steps"]), lvl * dsp.gain(2.0))
                for th, h in self.stutter(wd, t1, s["beat"], plan=((4, 0.5), (4, 0.25), (4, 0.125)), rise=0.0, hp_to=400):
                    self.place(chops, h, th)
                self.place(chops, self.throw_with_verb(wd, s["beat"], repeats=4, fb=0.5, verb=0.5), t1)
            else:
                raise ValueError(f"unknown chop kind {kind!r}")
            events.append(f"{mmss(t)} {kind:10s} {src} over {n} bar {bar}")

    def perc(self, segs, bed, fxbus, events):
        """PERC = [(bed, file, source bar or None, loop bars, from bar, to bar, dB), ...]: a percussion loop (high-passed,
        a short room) laid under a beatless part so it keeps a pulse."""
        for (n, f, sbar, nbars, b0, b1, dbo) in self.PERC:
            f = f if os.path.isabs(f) else self.mix.p(f)
            s = self.seg_at(segs, n, b0)
            L = 4 * s["beat"]
            loop = dsp.hpf(dsp.load(f, self.bar_t(n, sbar), nbars * L) if sbar else dsp.load(f)[: int(nbars * L * SR)], 500)
            t0, t1 = self.gtime(segs, n, b0), self.gtime(segs, n, b1)
            n_tot = int((t1 - t0) * SR)
            lay = np.concatenate([loop] * (n_tot // len(loop) + 1))[:n_tot]
            lay = dsp.fades(lay * np.clip(np.arange(n_tot) / (2 * L * SR), 0, 1)[:, None], 0.003, 0.060)
            lay = self.level_to(lay, self.local_rms(bed, t0, (t1 - t0)) * dsp.gain(dbo))
            self.place(fxbus, lay, t0)
            self.place(fxbus, dsp.reverb(lay, decay=0.6)[: len(lay) + int(0.6 * SR)] * 0.25, t0, edge=False)
            events.append(f"{mmss(t0)} percussion from {os.path.basename(f)} under {n} bars {b0}-{b1 - 1}")

    # ---------------- chopped parts ----------------
    MUT = {"stutter": "xxrr", "drop": "----", "rev": "v---", "push": "x-xx"}

    def hits_of(self, name):
        """The hook's hits as (audio, attack offset s): PICK[name] = [[a, b], ...] in hook seconds, else slices.json."""
        if name not in self._clip:
            x = dsp.load(self.SRCS[name][0])
            rows = self.PICK.get(name) or [r[:2] for r in self.SLICES.get(name, []) if r[1] - r[0] >= 0.06]
            if not rows:
                raise ValueError(f"no hits for {name}: run `fableton-engine slices` or give PICK[{name!r}]")
            out = []
            for a, b in rows:
                h = x[max(0, int((a - 0.003) * SR)):int(b * SR)]
                env = np.abs(h.mean(1))
                w = int(0.004 * SR)
                sm = np.convolve(env, np.ones(w) / w, mode="same")[: int(0.12 * SR)]
                atk = int(np.argmax(sm > 0.5 * sm.max())) / SR if len(sm) else 0.0
                out.append((h, atk))
            self._clip[name] = out
        return self._clip[name]

    def patterns(self, segs, bed, buf):
        """PATTERNS rows (bed, first bar, last bar, hook, [motif bar 1, motif bar 2], slice order, dB under the bed,
        swing, mutation). A motif bar is 16 steps: x hit, X accent (+3 dB), g ghost (-9 dB), s short, r 32nd roll,
        v reversed swell, - rest. The motif plays as written and mutates only on the last beat of each 4-bar phrase
        (stutter, drop, rev, push); hits are swung on the off-16ths, moved by BED_LEAD (the bed's drum pocket, from
        `groove`) and choked (a new hit cuts the last one off)."""
        for row in self.PATTERNS:
            n, b0, b1, name, motif, order, under, swing, mut = row
            hits = self.hits_of(name)
            placed = []
            for bar in range(b0, b1 + 1):
                steps = list(motif[(bar - b0) % len(motif)])
                if mut and ((bar - b0) % 4 == 3 or bar == b1):
                    steps[12:16] = list(self.MUT[mut])
                j = 0
                for i, ch in enumerate(steps):
                    if ch == "-":
                        continue
                    t = self.beat_time(segs, n, bar, 1 + i / 4)
                    step = self.beat_time(segs, n, bar, 1 + (i + 1) / 4) - t
                    if i % 2 == 1:
                        t += (swing - 0.5) * 2 * step
                    t += self.BED_LEAD.get(n, 0.0)
                    h, atk = hits[order[j % len(order)] % len(hits)]
                    j += 1
                    gdb = {"X": 3.0, "g": -9.0}.get(ch, 0.0)
                    if ch == "r":
                        g = h[: max(int(step / 4 * SR) - 30, 64)]
                        seg = np.zeros((int(step * SR) + 64, 2), np.float32)
                        for k in range(4):
                            w_ = dsp.fades(dsp.varispeed(g, 80 * k), 0.001, 0.004)
                            i0 = int(k * step / 4 * SR)
                            seg[i0:i0 + len(w_)] += w_[: len(seg) - i0]
                        h2, a2 = seg, 0.003
                    elif ch == "v":
                        h2, a2 = h[: int(2 * step * SR)][::-1].copy(), 0.0
                        t -= len(h2) / SR - step * 0.25
                    elif ch in "sg":
                        h2, a2 = h[: int(step * SR)], atk
                    else:
                        h2, a2 = h[: int(0.6 * SR)], atk
                    h2 = dsp.fades(dsp.hpf(h2, 150), 0.003, 0.012)
                    placed.append((t - a2, self.level_to(h2, self.local_rms(bed, t, 2.0) * dsp.gain(-under + gdb))))
                    self.PAT_HITS.append((round(t, 3), name, ch))
            placed.sort(key=lambda p: p[0])
            for k, (t, h2) in enumerate(placed):  # choke
                if k + 1 < len(placed):
                    L = int((placed[k + 1][0] - t) * SR)
                    if 0 < L < len(h2):
                        h2 = dsp.fades(h2[: L], 0.0, min(0.010, L / SR / 2))
                self.place(buf, h2, t, edge=False)

    # ---------------- master + checks ----------------
    def master(self, mix):
        l0 = self.lufs(mix)
        pre = self.S["MASTER_LUFS"] - l0
        return dsp.limiter(mix * dsp.gain(pre), ceiling_db=self.S["CEILING_DB"]), l0, pre

    @staticmethod
    def hf_db(x, t, ms=6.0):
        i, w = int(t * SR), int(ms / 1000 * SR)
        seg = x[max(0, i - w // 2): i + w // 2]
        return dsp.db(dsp.rms(dsp.hpf(np.ascontiguousarray(seg), 6000, 2))) if len(seg) > 8 else -120.0

    def checks(self, mix, ref, gain_master, joins, intentional, edges):
        """Pops: >6 kHz energy in 6 ms windows at seams and edit edges against the untouched material and the +-20 ms
        around it. Dropouts: 20-200 ms RMS holes over 6 dB not in the untouched material and not a planned silence."""
        rep = []
        tp = dsp.true_peak_db(mix)
        rep.append(f"true peak {tp:.2f} dBTP ({'OK' if tp <= -1.0 else 'FAIL'} <= -1)")
        refm = ref * gain_master
        pops = []
        for kind, t, what in joins + edges:
            for dt in np.arange(-0.03, 0.031, 0.003):
                m, r = self.hf_db(mix, t + dt), self.hf_db(refm, t + dt)
                nb = max(self.hf_db(mix, t + dt - 0.02), self.hf_db(mix, t + dt + 0.02))
                if m > r + 6 and m > nb + 6 and m > -60:
                    pops.append((t + dt, m - max(r, nb), what))
                    break
        rep.append(f"seams/edges checked {len(joins) + len(edges)}; pops {len(pops)}")
        rep += [f"  POP {mmss(t)} +{d:.1f} dB HF spike, {w}" for t, d, w in pops[:30]]
        dm, dr = dsp.dropouts(mix), dsp.dropouts(refm)
        rt = np.array([d[0] for d in dr]) if dr else np.array([-9.0])
        new = [d for d in dm if np.abs(rt - d[0]).min() > 0.05 and not any(a - 0.06 <= d[0] <= b + 0.06 for a, b in intentional)]
        rep.append(f"RMS dropouts >6 dB for 20-200 ms caused by edits: {len(new)} (native to the records: {len(dm) - len(new)})")
        rep += [f"  DROPOUT {mmss(t)} {dur:.0f} ms, {depth:.1f} dB" for t, dur, depth in new[:60]]
        return rep, tp, new


def run(mix: Mix, rnd: str = "1", log=print) -> str:
    """Render one round: renders/r<N>.wav (mastered), -bed.flac and -vox.flac (half-gain buses for measuring), and
    -report.txt / -segs.json (the cue, every event, joins, master and checks)."""
    eng = Engine(mix)
    segs, cue_log, mixed, bed, chops, joins, intentional, events, ref = eng.render()
    out, l0, pre = eng.master(mixed)
    tp0 = dsp.true_peak_db(out)
    if tp0 > -1.10:  # the limiter's 4x estimate can sit a hair under the real true peak
        trim = -1.18 - tp0
        out = (out * dsp.gain(trim)).astype(np.float32)
        pre += trim
    out[: int(0.004 * SR)] *= np.linspace(0, 1, int(0.004 * SR), dtype=np.float32)[:, None]
    out = out[: int((segs[-1]["end"] + 5.0) * SR)]
    k = int(mix.settings["END_FADE_S"] * SR)
    out[-k:] *= (np.cos(np.linspace(0, np.pi / 2, k)) ** 2).astype(np.float32)[:, None]
    base = mix.render_base(rnd)
    dsp.save_wav(base + ".wav", out)
    dsp.save_wav(base + "-bed.flac", np.clip((mixed - chops)[: len(out)] * 0.5, -1, 1), codec="flac")
    dsp.save_wav(base + "-vox.flac", np.clip(chops[: len(out)] * 0.5, -1, 1), codec="flac")
    rep, tp, _ = eng.checks(out, ref[: len(out)], dsp.gain(pre), joins, intentional, [("chop", t, "chop edge") for t in eng.CHOP_EDGES])
    events.sort()
    with open(base + "-report.txt", "w") as f:
        f.write("CUE\n" + "\n".join(cue_log) + "\n\nEVENTS\n" + "\n".join(events) + "\n\nJOINS\n")
        f.write("\n".join(f"{mmss(t)} {k_} {w}" for k_, t, w in joins))
        f.write(f"\n\nMASTER: mix {l0:.1f} LUFS -> {mix.settings['MASTER_LUFS']} (gain {pre:+.1f} dB), "
                f"limiter ceiling {mix.settings['CEILING_DB']}\n")
        f.write("\nCHECKS\n" + "\n".join(rep) + "\n")
    json.dump({"segs": [{k_: s[k_] for k_ in ("t", "a", "b", "start", "end", "beat")} for s in segs], "hits": eng.PAT_HITS},
              open(base + "-segs.json", "w"), indent=1)
    log("\n".join(cue_log))
    log("\n".join(r for r in rep if not r.startswith("  DROPOUT")))
    log(f"wrote {base}.wav: {mmss(len(out) / SR)}")
    return base + ".wav"
