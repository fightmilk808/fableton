"""Measure a render: holes, energy dips, borrowed-vocal levels, weak beats in a bed, and the groove of chopped parts.

These say what the numbers say. They do not hear the mix; a clean measure is "measured, not heard"."""
from __future__ import annotations

import json

import numpy as np
import pyloudnorm as pyln

from . import dsp
from .project import Mix

SR = dsp.SR


def _mm(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def render(mix: Mix, rnd: str, fade: float = 12.0, log=print) -> dict:
    """Level per 1 s, holes under -40 dBFS, an energy pass (3 s short-term loudness and the 30-120 Hz band against
    their running 30 s medians; dips over 4 LU / 6 dB lasting 2 s+) and every borrowed-vocal run's level under the
    bed (target 10-12 dB under, 6-12 the working range)."""
    base = mix.render_base(rnd)
    x, bed, vox = dsp.load(base + ".wav"), dsp.load(base + "-bed.flac"), dsp.load(base + "-vox.flac")
    dur = len(x) / SR
    m = x.mean(1)
    one = [(i / SR, dsp.db(dsp.rms(m[i:i + SR]))) for i in range(0, len(m) - SR, SR)]
    holes = [(t, v) for t, v in one if v < -40 and t < dur - fade]
    lufs = pyln.Meter(SR).integrated_loudness(x.astype(np.float64))
    tp = dsp.true_peak_db(x)
    log(f"length {_mm(dur)}; integrated {lufs:.2f} LUFS, true peak {tp:.2f} dBTP")
    log(f"1 s windows under -40 dBFS before the last {fade:.0f} s: {len(holes)} {[(_mm(t), round(v, 1)) for t, v in holes]}")

    meter = pyln.Meter(SR, block_size=0.400)
    st = []
    for i in range(0, len(x) - 3 * SR, SR):
        try:
            st.append(meter.integrated_loudness(x[i:i + 3 * SR].astype(np.float64)))
        except ValueError:
            st.append(-70.0)
    st = np.array(st)
    low = np.array([dsp.db(dsp.rms(dsp.lpf(dsp.hpf(x[i:i + SR], 30, 2), 120, 4))) for i in range(0, len(x) - SR, SR)])

    def dips(series, thr):
        out, run = [], []
        for k, v in enumerate(series):
            ref = np.median(series[max(0, k - 30):k + 1])
            if k < dur - fade and ref - v > thr:
                run.append((k, ref - v))
            else:
                if len(run) >= 2:
                    out.append(run)
                run = []
        if len(run) >= 2:
            out.append(run)
        return [(_mm(r[0][0]), len(r), round(max(d for _, d in r), 1)) for r in out]

    energy, lowd = dips(st, 4.0), dips(low, 6.0)
    log(f"energy dips (3 s short-term vs 30 s median, >4 LU, 2 s+): {energy}")
    log(f"low-end dips (30-120 Hz vs 30 s median, >6 dB, 2 s+): {lowd}")

    va = np.abs(vox.mean(1))
    h = int(0.05 * SR)
    act = np.array([va[i:i + h].max() for i in range(0, len(va) - h, h)]) > dsp.gain(-50) * max(va.max(), 1e-9) * 10
    runs, k = [], 0
    while k < len(act):
        if act[k]:
            j = k
            while j < len(act) and (act[j] or (j + 12 < len(act) and act[j:j + 12].any())):
                j += 1
            runs.append((k * h, j * h))
            k = j
        else:
            k += 1
    vocals = []
    for a, b in runs:
        if (b - a) / SR < 0.5:
            continue
        v = vox[a:b]
        on = v[np.abs(v.mean(1)) > 0.05 * np.abs(v).max()]
        vocals.append((_mm(a / SR), _mm(b / SR), round(dsp.db(dsp.rms(bed[a:b])) - dsp.db(dsp.rms(on)), 1)))
    log("borrowed vocals (start-end, dB under the bed):")
    for a, b, u in vocals:
        log(f"  {a}-{b}  {u:5.1f}")
    return {"lufs": lufs, "true_peak": tp, "holes": holes, "energy_dips": energy, "low_dips": lowd, "vocals": vocals}


def holes(mix: Mix, bed: str, a: int, b: int, log=print) -> list:
    """Beat-by-beat level of a prepared bed over bars a..b-1: beats more than 9 dB (full) or 14 dB (30-120 Hz) under
    the bed's median are native stops or thin beats; patch them with HOLDS or leave them as intended breaks."""
    g = mix.load("prep/grids.json")[bed]
    x = dsp.load(mix.p("prep", f"{bed}.wav"))
    lo = dsp.lpf(dsp.hpf(x, 30, 2), 120, 4)
    rows = []
    for bar in range(a, b):
        for bt in range(4):
            t = g["first_downbeat"] + ((bar - 1) * 4 + bt) * g["beat"]
            i, e = int(t * SR), int((t + g["beat"]) * SR)
            rows.append((bar, bt + 1, dsp.db(dsp.rms(x[i:e])), dsp.db(dsp.rms(lo[i:e]))))
    fm, lm = np.median([r[2] for r in rows]), np.median([r[3] for r in rows])
    bad = [(bar, bt, round(f, 1), round(l_, 1)) for bar, bt, f, l_ in rows if f < fm - 9 or l_ < lm - 14]
    log(f"{bed} bars {a}-{b - 1}: median full {fm:.1f} low {lm:.1f}; {len(bad)} weak beats")
    for bar, bt, f, l_ in bad:
        log(f"   bar {bar} beat {bt}: full {f:6.1f}  low {l_:6.1f}")
    return bad


def groove(mix: Mix, rnd: str, log=print) -> dict:
    """Every pattern hit's onset (found in the vocal bus within +-60 ms of where it was placed) against the bed's
    nearest drum onset (2-8 kHz). A part is in the pocket when its median offset to the drums is within about +-15 ms;
    the median per bed is what BED_LEAD should be."""
    import librosa

    base = mix.render_base(rnd)
    segs = json.load(open(base + "-segs.json"))
    bed = dsp.load(base + "-bed.flac").mean(1)
    vox = dsp.load(base + "-vox.flac").mean(1)
    hop = 64
    band = dsp.hpf(dsp.lpf(np.stack([bed, bed], 1), 8000), 2000).mean(1)
    bed_on = librosa.onset.onset_detect(y=band, sr=SR, hop_length=hop, units="time", backtrack=False)
    vox_env = librosa.onset.onset_strength(y=vox, sr=SR, hop_length=hop)
    by_bed: dict = {}
    for t, name, ch in segs["hits"]:
        s = next((x for x in segs["segs"] if x["start"] <= t < x["end"] + 0.5), None)
        i0, i1 = int((t - 0.06) * SR / hop), int((t + 0.06) * SR / hop)
        if s is None or i1 <= i0 or i1 >= len(vox_env) or not len(bed_on):
            continue
        tv = (i0 + int(np.argmax(vox_env[i0:i1]))) * hop / SR
        j = np.argmin(np.abs(bed_on - t))
        d = (tv - bed_on[j]) * 1000 if abs(bed_on[j] - t) < 0.08 else np.nan
        by_bed.setdefault(s["t"], []).append(d)
    lead = {}
    for n, rows in by_bed.items():
        dd = np.array([r for r in rows if np.isfinite(r)])
        med = float(np.median(dd)) if len(dd) else float("nan")
        lead[n] = round(-med / 1000, 4) if len(dd) else 0.0
        log(f"{n:12s} {len(rows):4d} hits, vs bed drums median {med:+5.1f} ms ({len(dd)} near a drum hit)")
    log(f"BED_LEAD suggestion (seconds, add to the current values): {lead}")
    return lead
