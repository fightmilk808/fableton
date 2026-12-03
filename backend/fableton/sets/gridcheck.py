"""How far a track's drum hits sit from its analysed beat grid, in ms (positive = drums late)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

HOP = 32


def grid_offsets(db_path: Path, track_ids: list[int], log=print) -> dict[int, float]:
    """Return {track id: offset in seconds} and print the offset per third of the track."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    out: dict[int, float] = {}
    for tid in track_ids:
        t = conn.execute("select * from tracks where id=?", (tid,)).fetchone()
        bpm, first = float(t["bpm"]), float(t["first_downbeat_s"])
        y, sr = sf.read(Path(t["stems_dir"]) / "drums.wav", dtype="float32")
        y = y.mean(axis=1)
        env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP, aggregate=np.median)
        times = np.arange(len(env)) * HOP / sr
        grid = np.arange(first, len(y) / sr - 1, 60.0 / bpm / 2)  # eighth notes
        lags = np.arange(-0.14, 0.1401, 0.002)
        best = lags[int(np.argmax([np.interp(grid + lag, times, env).sum() for lag in lags]))]
        parts = []
        for a, b in ((0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1)):
            g = grid[int(len(grid) * a) : int(len(grid) * b)]
            parts.append(lags[int(np.argmax([np.interp(g + lag, times, env).sum() for lag in lags]))])
        out[tid] = float(best)
        log(f"{tid:>3} {t['title'][:34]:<34} {bpm:7.2f} BPM  offset {best * 1000:+5.0f} ms   by third: " + ", ".join(f"{p * 1000:+.0f}" for p in parts))
    return out
