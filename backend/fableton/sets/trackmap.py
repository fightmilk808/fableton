"""Per-phrase stem energy for every track with stems, read-only.

For each 8-bar phrase on the track's own grid: where it starts, its index in Fableton's
phrase list, and how loud each stem is (dB below that stem's loudest phrase).
"""
import json
import sqlite3
import wave
from pathlib import Path

import numpy as np

STEMS = ["vocals", "drums", "bass", "other"]


def stem_rms(path: Path, bounds: list[tuple[float, float]]) -> list[float]:
    with wave.open(str(path), "rb") as w:
        sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        data = np.frombuffer(w.readframes(n), dtype=np.int16).reshape(-1, ch).astype(np.float32) / 32768.0
    mono = data.mean(axis=1)
    out = []
    for a, b in bounds:
        seg = mono[int(a * sr) : int(b * sr)]
        out.append(float(np.sqrt(np.mean(seg**2))) if seg.size else 0.0)
    return out


def track_map(row: sqlite3.Row) -> dict:
    bpm = float(row["bpm"])
    first = float(row["first_downbeat_s"] or 0.0)
    phrases = json.loads(row["phrase_s"])
    dur = float(row["duration_s"])
    plen = 32 * 60.0 / bpm
    grid = []
    k = 0
    while first + k * plen < dur - plen * 0.5:
        start = first + k * plen
        idx = next((i for i, p in enumerate(phrases) if abs(p - start) < 0.02), None)
        jumps = [round((p - start) / (plen / 8), 1) for p in phrases if start + 0.02 < p < start + plen - 0.02]
        grid.append({"k": k, "start": round(start, 2), "index": idx, "jump_bars": jumps})
        k += 1
    bounds = [(g["start"], g["start"] + plen) for g in grid]
    levels = {}
    for s in STEMS:
        r = np.array(stem_rms(Path(row["stems_dir"]) / f"{s}.wav", bounds))
        levels[s] = r
    for i, g in enumerate(grid):
        for s in STEMS:
            peak = float(levels[s].max()) or 1.0
            v = float(levels[s][i])
            g[s] = round(20 * np.log10(max(v, 1e-6) / peak), 1)
            g[s + "_abs"] = round(20 * np.log10(max(v, 1e-6)), 1)
    return {"id": row["id"], "title": row["title"], "bpm": bpm, "camelot": row["camelot"], "phrase_seconds": round(plen, 2), "grid": grid}


def bar(db: float) -> str:
    """0 dB = full, -24 dB or lower = empty, five steps."""
    n = max(0, min(5, round((db + 24) / 24 * 5)))
    return "#" * n + "." * (5 - n)


def track_maps(db_path: Path, out_path: Path, only: set[int] | None = None, log=print) -> dict:
    """Map every track with stems (or just `only`), print the maps, write them as JSON."""
    only = only or set()
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    maps = {}
    for row in conn.execute("select * from tracks where stems_state = 'ready' and bpm > 0 order by id"):
        if only and row["id"] not in only:
            continue
        m = track_map(row)
        maps[row["id"]] = m
        log(f"\n== {m['id']} {m['title'][:50]} | {m['bpm']} BPM {m['camelot']} | phrase {m['phrase_seconds']}s | abs peak dB v/d/b/o "
              f"{max(g['vocals_abs'] for g in m['grid'])}/{max(g['drums_abs'] for g in m['grid'])}/{max(g['bass_abs'] for g in m['grid'])}/{max(g['other_abs'] for g in m['grid'])}")
        log("  k idx  time   vox   drm   bas   oth")
        for g in m["grid"]:
            t = g["start"]
            log(f" {g['k']:>2} {str(g['index']):>3} {int(t // 60)}:{int(t % 60):02d}  {bar(g['vocals'])} {bar(g['drums'])} {bar(g['bass'])} {bar(g['other'])}" + (f"  jump@bar {g['jump_bars']}" if g["jump_bars"] else ""))
    json.dump(maps, open(out_path, "w"), indent=1)
    return maps
