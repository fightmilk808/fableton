"""Prepare a mix's material: sources from stems, grids, stretched beds, vocal hooks and their hits."""
from __future__ import annotations

import os
import subprocess
import tempfile

import numpy as np

from . import dsp, grid
from .project import Mix

SR = dsp.SR


def names(mix: Mix) -> list[str]:
    """Every record the plan uses: its beds, then the extra TRACKS its hooks come from."""
    return list(mix.beds) + [n for n in mix.plan.get("TRACKS", {}) if n not in mix.beds]


def sources(mix: Mix, only=None, log=print) -> None:
    """src/<name>.wav for each record. A bed with source="instrumental" is drums + bass + other (no vocal anywhere in
    it); "full" (the default) is all four stems, the record as itself. Summing stems keeps every file at lag 0 against
    the stems, so drum and vocal stems line up with the bed without a correlation fit."""
    for n in only or names(mix):
        out = mix.src(n)
        if os.path.exists(out):
            continue
        tid = mix.track_id(n)
        st = mix.lib.stems(tid)
        kind = mix.beds.get(n, {}).get("source", "full")
        keys = ("drums", "bass", "other") if kind == "instrumental" else ("drums", "bass", "other", "vocals")
        x = sum(st[k] for k in keys).astype(np.float32)
        dsp.save_wav(out, x)
        log(f"{n}: {mix.lib.name(tid)} [{kind}] {len(x) / SR:.1f} s, rms {dsp.db(dsp.rms(x)):.1f} dB, "
            f"vocal rms {dsp.db(dsp.rms(st['vocals'])):.1f} dB")


def beats(mix: Mix, only=None, log=print) -> None:
    from . import beats as bt

    for n in only or names(mix):
        bt.track_to(mix.src(n), mix.beats_json(n))
        log(f"{n}: beats ready")


def grids(mix: Mix, only=None, log=print) -> dict:
    """Fit each record's grid. The nominal tempo is BEDS[n]["nominal"] (or TRACKS_NOMINAL[n]) when given, else the
    best of grid.scan(); fits are logged so a low downbeat agreement is seen before it is cut on."""
    import json

    out = mix.load("grids.json")
    nominal = {**{n: b.get("nominal") for n, b in mix.beds.items()}, **mix.plan.get("TRACKS_NOMINAL", {})}
    for n in only or names(mix):
        j = json.load(open(mix.beats_json(n)))
        if nominal.get(n):
            t, P, f, e, a = grid.fit(j["beats"], j["downbeats"], nominal[n])
            g = {"bpm": t, "beat": P, "first_downbeat": f, "fit_err_ms": e, "downbeat_agree": a}
        else:
            cands = grid.scan(j["beats"], j["downbeats"])
            if not cands:
                log(f"{n}: no grid fits; give BEDS[{n!r}]['nominal']")
                continue
            g = cands[0]
            alts = ", ".join(f"{c['tag']} {c['bpm']:.2f} ({c['fit_err_ms']:.0f} ms, {c['downbeat_agree']:.2f})"
                             for c in cands[1:])
            log(f"{n}: picked {g['tag']}; alternatives {alts}")
        x = dsp.load(mix.src(n))
        tid = mix.track_id(n)
        out[n] = grid.bar_map(g, x, mix.lib.stem(tid, "drums"), mix.lib.stem(tid, "vocals"))
        flag = "" if g["fit_err_ms"] <= 12 and g["downbeat_agree"] >= 0.6 else "  <- weak grid, check before using"
        log(f"{n}: {g['bpm']:.3f} BPM, first downbeat {g['first_downbeat']:.3f} s, fit {g['fit_err_ms']:.1f} ms, "
            f"downbeats agree {g['downbeat_agree']:.2f}, {len(out[n]['bars'])} bars{flag}")
        mix.save("grids.json", out)
    return out


def stretch(x: np.ndarray, ratio: float) -> np.ndarray:
    """rubberband R2 crisp time-stretch (pitch kept). Fed at x0.25 and scaled back, since rubberband clips at full scale."""
    if abs(ratio - 1) < 0.0005:
        return x.astype(np.float32)
    import soundfile as sf

    for pre in (0.25, 0.125):
        with tempfile.TemporaryDirectory() as td:
            fi, fo = os.path.join(td, "i.wav"), os.path.join(td, "o.wav")
            sf.write(fi, (x * pre).astype(np.float32), SR, subtype="FLOAT")
            subprocess.run(["rubberband", "-q", "-c", "6", "-t", f"{ratio:.8f}", fi, fo], check=True, capture_output=True)
            y = sf.read(fo, dtype="float32")[0]
        if np.abs(y).max() < 0.998:
            return (y / pre).astype(np.float32)
    raise RuntimeError("rubberband output at the clamp")


def beds(mix: Mix, only=None, log=print) -> dict:
    """Cut each bed to the bars the mix uses (plus margins) and pre-stretch it, and its drum stem, to the bed's zone
    tempo. Bar numbers are kept in the cut copy, so the cue keeps addressing the record's own bars."""
    G = mix.load("grids.json")
    out = mix.load("prep/grids.json")
    mb0, mb1 = mix.settings["MARGIN_BARS"]
    for n in only or list(mix.beds):
        spec = mix.beds[n]
        a, b, tgt = spec["a"], spec["b"], spec.get("bpm") or G[n]["bpm"]
        g = G[n]
        x = dsp.load(mix.src(n))
        dr = mix.lib.stem(mix.track_id(n), "drums")[: len(x)]
        bt = lambda k: g["first_downbeat"] + (k - 1) * 4 * g["beat"]  # noqa: E731
        t0, t1 = max(0.0, bt(a - mb0)), min(len(x) / SR, bt(b + mb1))
        i0, i1 = int(t0 * SR), int(t1 * SR)
        ratio = g["bpm"] / tgt
        y, yd = stretch(x[i0:i1], ratio), stretch(dr[i0:i1], ratio)
        dsp.save_wav(mix.p("prep", f"{n}.wav"), y)
        dsp.save_wav(mix.p("prep", f"{n}_drums.wav"), yd)
        out[n] = {"bpm": tgt, "beat": 60 / tgt, "first_downbeat": (g["first_downbeat"] - t0) * ratio, "src_t0": t0,
                  "ratio": ratio, "bars_used": [a, b], "src_bpm": g["bpm"]}
        mix.save("prep/grids.json", out)
        log(f"{n}: cut {t0:.2f}-{t1:.2f} s, x{ratio:.5f} {g['bpm']:.2f} -> {tgt} BPM, {len(y) / SR:.1f} s, "
            f"peak {np.abs(y).max():.2f}")
    return out


def hooks(mix: Mix, only=None, log=print) -> dict:
    """Cut each hook from its record's vocal stem. HOOKS[name] = (record, start s, end s, wanted downbeat s or None,
    fade out s, note). With a wanted downbeat the anchor is the nearest bar line of the record's own grid, so the
    phrase lands on the bed's bar; None is a spoken line (anchored 50 ms in, never stretched)."""
    G = mix.load("grids.json")
    fxm = mix.load("prep/fx/fx.json")
    for n, (rec, a, b, want, fo, note) in mix.plan.get("HOOKS", {}).items():
        if only and n not in only:
            continue
        x = dsp.fades(mix.lib.stem(mix.track_id(rec), "vocals", a, b - a), 0.01, fo)
        g = G[rec]
        if want is None:
            anchor = 0.05
        else:
            bars = [t for t in g["bars"] if a - 0.5 <= t <= b] or [want]
            anchor = min(bars, key=lambda t: abs(t - want)) - a
        dsp.save_wav(mix.p("prep", "fx", f"{n}.wav"), x)
        fxm[n] = {"anchor": round(anchor, 3), "len": round(len(x) / SR, 3), "bpm": g["bpm"], "note": note}
        log(f"{n}: {len(x) / SR:.2f} s, anchor {anchor:.3f}, peak {float(np.abs(x).max()):.2f}  ({note})")
    mix.save("prep/fx/fx.json", fxm)
    return fxm


def slices(mix: Mix, only=None, log=print) -> dict:
    """Cut every hook into its hits (syllables, whoops) so patterns can play them as percussion. Onsets by librosa,
    backtracked to the quiet before each attack; each hit runs to the next onset (at most 0.9 s); bleed and breaths
    more than 18 dB under the loudest hit are dropped. slices.json = {hook: [[start, end, peak dB], ...]}."""
    import librosa

    fxm = mix.load("prep/fx/fx.json")
    out = mix.load("prep/fx/slices.json")
    for n in only or sorted(fxm):
        x = dsp.load(mix.p("prep", "fx", f"{n}.wav")).mean(1)
        on = librosa.onset.onset_detect(y=x, sr=SR, hop_length=256, backtrack=True, units="time", delta=0.12, wait=4)
        env = np.abs(x)
        rows = []
        for i, a in enumerate(on):
            b = min(on[i + 1] if i + 1 < len(on) else len(x) / SR, a + 0.9)
            seg = env[int(a * SR):int(b * SR)]
            if len(seg) < int(0.03 * SR):
                continue
            rows.append([round(float(a), 4), round(float(b), 4), round(float(20 * np.log10(seg.max() + 1e-9)), 1)])
        top = max((r[2] for r in rows), default=0)
        out[n] = [r for r in rows if r[2] > top - 18]
        log(f"{n}: {len(out[n])} hits")
    mix.save("prep/fx/slices.json", out)
    return out
