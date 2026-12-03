"""Rebuild a plan offline from its slices: an approximation for analysis, not a recording.

Timing, layers, stem mutes, volume moves and fader levels follow the plan. Time-stretch is
ffmpeg's atempo rather than Live's warp engine and the fader law is approximate, so use the
result for relative balance and structure, and a real recording for absolute level.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from fableton.library.separate import STEM_FILES
from fableton.library.slices import slice_path
from fableton.sets.plan import PHRASE, entry, mask_of

SR = 44100
STEMS = [Path(n).stem for n in STEM_FILES]


def fader_db(v: float) -> float:
    """Live's fader near the top: 0.85 is 0 dB and each 0.027 is about 1 dB."""
    return (v - 0.85) * 37.0


def _stretch(path: Path, t0: float, t1: float, rate: float) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{t0:.6f}", "-t", f"{t1 - t0:.6f}", "-i", str(path), "-filter:a", f"atempo={rate:.6f}", "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2)


def _fit(a: np.ndarray, n: int) -> np.ndarray:
    if len(a) >= n:
        return a[:n]
    return np.vstack([a, np.zeros((n - len(a), 2), dtype=np.float32)])


def _expand(a: dict) -> list[tuple[int, int, int]]:
    """(window offset, phrase index, bars) for every window the appearance covers."""
    out, w = [], 0
    for ph in a["phrases"]:
        idx, bars = entry(ph)
        for x in range(bars // 8):
            out.append((w + x, idx, bars))
        w += bars // 8
    return out


def _state_at(a: dict, r: int, beat: float) -> tuple[list[bool], float]:
    """(stems on, fader) for appearance `a` in its window `r` at `beat`."""
    on = [ch != "-" for ch in a.get("stems", "VDBO")]
    vol = a.get("vol", 0.72)
    for rel, b, kind, val in sorted(a.get("events", []), key=lambda e: (e[0], e[1])):
        if (rel, b) <= (r, beat):
            if kind == "stems":
                on = [ch != "-" for ch in val]
            elif kind == "vol":
                vol = val
    if a.get("thin"):
        at = float(a["thin"] if a["thin"] is not True else 24.0)
        last = sum(entry(ph)[1] // 8 for ph in a["phrases"]) - 1
        if r == last and beat >= at:
            on[1] = on[2] = False
    return on, vol


def bounce(plan, db_path: Path, out_dir: Path, log=print) -> dict:
    """Write mix_full.wav (32-bit float), bed and vocal buses (FLAC, -6 dB) and timeline.json."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    out_dir.mkdir(parents=True, exist_ok=True)
    tracks = {r["id"]: r for r in conn.execute("select * from tracks")}
    spans = {id(a): _expand(a) for a in plan.APPEARANCES}
    last = max(a["start"] + len(spans[id(a)]) for a in plan.APPEARANCES)
    tempo_events: dict[int, list] = {}
    for p, beat, kind, val in getattr(plan, "EVENTS", []):
        if kind == "tempo":
            tempo_events.setdefault(p, []).append((float(beat), float(val)))
    tempo = float(plan.TEMPO0)
    beds, vox, timeline, t = [], [], [], 0
    for w in range(last):
        active = [(a, r, idx, bars) for a in plan.APPEARANCES for r, idx, bars in spans[id(a)] if a["start"] + r == w]
        cuts = {0.0, float(PHRASE)} | {b for b, _ in tempo_events.get(w, [])}
        for a, r, _, _ in active:
            cuts |= {float(b) for rel, b, kind, _ in a.get("events", []) if rel == r}
            if a.get("thin") and r == len(spans[id(a)]) - 1:
                cuts |= {float(a["thin"] if a["thin"] is not True else 24.0) - 0.5, float(a["thin"] if a["thin"] is not True else 24.0) + 0.5}
        cuts = sorted(c for c in cuts if 0.0 <= c <= PHRASE)
        row = {"window": w, "start_s": round(t / SR, 3), "tempo_at_start": tempo, "layers": []}
        for a, r, idx, bars in active:
            tr = tracks[a["track"]]
            on, vol = _state_at(a, r, 0.0)
            row["layers"].append({"name": a["name"], "deck": a["deck"] + 1, "track": tr["title"], "track_bpm": tr["bpm"], "camelot": tr["camelot"], "phrase_index": idx, "bars": bars, "stems_on": "".join(c if o else "-" for c, o in zip("VDBO", on)), "fader_db": round(fader_db(vol), 1), "pitch": a.get("pitch", 0)})
        for b0, b1 in zip(cuts, cuts[1:]):
            for eb, bpm in tempo_events.get(w, []):
                if eb <= b0:
                    tempo = bpm
            n = round((b1 - b0) * 60.0 / tempo * SR)
            bed_seg = np.zeros((n, 2), dtype=np.float32)
            vox_seg = np.zeros((n, 2), dtype=np.float32)
            for a, r, idx, bars in active:
                tr = tracks[a["track"]]
                bpm = float(tr["bpm"])
                on, vol = _state_at(a, r, b0)
                gain = 10 ** (fader_db(vol) / 20.0)
                sec_start = (r - _section_window(a, r)) * PHRASE  # beats into a section longer than 8 bars
                for i, stem in enumerate(STEMS):
                    if not on[i]:
                        continue
                    src = slice_path(Path(tr["stems_dir"]), idx, stem, bars)
                    audio = _fit(_stretch(src, (sec_start + b0) * 60.0 / bpm, (sec_start + b1) * 60.0 / bpm, tempo / bpm), n) * gain
                    (vox_seg if i == 0 else bed_seg).__iadd__(audio)
            beds.append(bed_seg)
            vox.append(vox_seg)
            t += n
        for eb, bpm in tempo_events.get(w, []):
            tempo = bpm
        row["tempo_at_end"] = tempo
        timeline.append(row)
        log(f"window {w:>2}  {row['start_s']:>7.1f}s  {row['tempo_at_start']:.0f}->{tempo:.0f}  " + " + ".join(f"{l['name']} [{l['stems_on']}]" for l in row["layers"]))
    beds_a, vox_a = np.vstack(beds), np.vstack(vox)
    full = beds_a + vox_a
    peak = float(np.max(np.abs(full)))
    sf.write(out_dir / "mix_full.wav", full, SR, subtype="FLOAT")
    sf.write(out_dir / "mix_beds_only.flac", np.clip(beds_a * 0.5, -1, 1), SR, subtype="PCM_16")
    sf.write(out_dir / "mix_vocals_only.flac", np.clip(vox_a * 0.5, -1, 1), SR, subtype="PCM_16")
    info = {"sample_rate": SR, "seconds": round(len(full) / SR, 1), "peak_dbfs": round(20 * np.log10(max(peak, 1e-9)), 2), "note": "Offline rebuild: ffmpeg atempo, approximate fader law. Buses are scaled by 0.5.", "timeline": timeline}
    json.dump(info, open(out_dir / "timeline.json", "w"), indent=1)
    return info


def _section_window(a: dict, r: int) -> int:
    """The window offset at which the section containing window `r` of `a` started."""
    w = 0
    for ph in a["phrases"]:
        bars = entry(ph)[1]
        if w <= r < w + bars // 8:
            return w
        w += bars // 8
    return r
