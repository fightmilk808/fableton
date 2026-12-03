"""Bar grids: fit a constant tempo and bar phase to beat-tracker output, then map each bar's energy.

A grid is {bpm, beat, first_downbeat, fit_err_ms, downbeat_agree, dur, bars, full, low, drums, vox}. Bars are 1-based:
bar k starts at first_downbeat + (k - 1) * 4 * beat. fit_err_ms is the median distance of the tracked beats from the
fitted grid; downbeat_agree is the share of tracked downbeats on the chosen bar phase. A grid under about 0.6 agreement,
or over about 12 ms error, is not one to cut on.
"""
from __future__ import annotations

import numpy as np

from . import dsp


def fit(beats, downs, bpm: float):
    """(tempo, beat s, first downbeat s, fit error ms, downbeat agreement) for a nominal tempo."""
    P = 60 / bpm
    b = np.asarray(beats, dtype=float)
    # keep beats that sit on the nominal grid (drops half-time and off-beat detections)
    ph = np.angle(np.exp(2j * np.pi * b / P).mean()) / (2 * np.pi) * P
    k = np.round((b - ph) / P)
    res = b - (ph + k * P)
    ok = np.abs(res) < 0.25 * P
    if ok.sum() < 8:
        raise ValueError("too few beats on the nominal grid")
    A = np.vstack([k[ok], np.ones(ok.sum())]).T
    for _ in range(3):  # robust refit
        (P2, c), *_ = np.linalg.lstsq(A, b[ok], rcond=None)
        r = b[ok] - (c + k[ok] * P2)
        keep = np.abs(r) < max(0.03, 3 * np.median(np.abs(r)))
        A = A[keep]
        ok_idx = np.nonzero(ok)[0][keep]
        ok = np.zeros_like(ok)
        ok[ok_idx] = True
    P = P2
    d = np.asarray(downs, dtype=float)
    if len(d) == 0:
        d = np.array([c])
    kd = np.round((d - c) / P).astype(int) % 4
    votes = np.bincount(kd, minlength=4)
    first = c + int(votes.argmax()) * P
    while first - 4 * P >= -1e-3:
        first -= 4 * P
    return 60 / P, P, first, float(np.median(np.abs(r))) * 1000, float(votes.max() / len(kd))


def scan(beats, downs):
    """Try the tracker's median tempo, half and double, each +-6 %, and return candidates best-first.

    Beat trackers misread half-time records and 3/4 vs 4/4 feels; the best fit by error is the grid to cut on, but
    look at the alternatives when downbeat agreement is low."""
    b = np.asarray(beats, dtype=float)
    med = 60 / np.median(np.diff(b))
    out = []
    for tag, nom in (("x1", med), ("half", med / 2), ("double", med * 2)):
        best = None
        for n in np.arange(nom * 0.94, nom * 1.06, 0.05):
            try:
                t, P, f, e, a = fit(beats, downs, n)
            except (ValueError, np.linalg.LinAlgError):
                continue
            if best is None or e < best["fit_err_ms"]:
                best = {"tag": tag, "bpm": t, "beat": P, "first_downbeat": f, "fit_err_ms": e, "downbeat_agree": a}
        if best:
            # coverage: the share of grid slots that hold a tracked beat. A double-time grid fits a record's beats
            # just as well but leaves every other slot empty; a half-time grid drops every other beat as off-grid.
            P = best["beat"]
            on = np.abs((b - best["first_downbeat"] + P / 2) % P - P / 2) < 0.25 * P
            slots = max(1.0, (b[-1] - b[0]) / P + 1)
            best["coverage"] = float(min(on.sum() / slots, len(b) / slots, 1.0) * (on.mean()))
            out.append(best)
    # good coverage first, then the tightest fit
    return sorted(out, key=lambda g: (g["coverage"] < 0.75, g["fit_err_ms"]))


def bar_map(grid: dict, mix: np.ndarray, drums: np.ndarray | None = None, vox: np.ndarray | None = None) -> dict:
    """Add per-bar dB maps to a grid: full mix, sub (under 120 Hz), drum stem and vocal stem."""
    sr = dsp.SR
    P, first = grid["beat"], grid["first_downbeat"]
    dur = len(mix) / sr
    bars = np.arange(first, dur - 4 * P, 4 * P)
    sub, full = dsp.lpf(mix, 120).mean(1), mix.mean(1)
    vm = vox.mean(1) if vox is not None else None
    dm = drums.mean(1) if drums is not None else None
    lo, fu, vo, dd = [], [], [], []
    for t in bars:
        i, e = int(max(t, 0) * sr), int((t + 4 * P) * sr)
        lo.append(dsp.db(dsp.rms(sub[i:e])))
        fu.append(dsp.db(dsp.rms(full[i:e])))
        vo.append(dsp.db(dsp.rms(vm[i:e])) if vm is not None else -99.0)
        dd.append(dsp.db(dsp.rms(dm[i:e])) if dm is not None else -99.0)
    return {**grid, "dur": dur, "bars": bars.tolist(), "full": fu, "low": lo, "drums": dd, "vox": vo}


def sections(grid: dict) -> dict:
    """Read a bar map: drop bars (sub jumps >= 8 dB over the two bars before, to >= -16 dB), bass-on stretches and
    vocal runs (3+ bars over -32 dB). These are where a bed can start, end, and carry a borrowed vocal."""
    lo, vo = np.array(grid["low"]), np.array(grid["vox"])
    drops = [k + 1 for k in range(2, len(lo)) if lo[k] > -16 and lo[k] - lo[k - 2:k].mean() >= 8]
    bass, cur = [], None
    for k in range(len(lo)):
        on = lo[k] > -20
        if cur is None or cur[0] != on:
            if cur:
                bass.append(cur)
            cur = [on, k + 1, k + 1]
        else:
            cur[2] = k + 1
    if cur:
        bass.append(cur)
    runs, s = [], None
    for k in range(len(vo)):
        if vo[k] > -32 and s is None:
            s = k + 1
        if (vo[k] <= -32 or k == len(vo) - 1) and s is not None:
            if k + 1 - s >= 3:
                runs.append((s, k))
            s = None
    return {"drops": drops, "bass_on": [(a, b) for on, a, b in bass if on and b - a >= 3], "vocal_runs": runs}
