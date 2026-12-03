"""Drum offset from the library grid per phrase (ms, positive = drums late), lag searched within half an eighth.

Run before any vocal rides another bed: the two tracks' offsets over the phrases that overlap should agree within
about 20 ms. "?" marks a phrase with no clear beat. A steady climb across phrases means the library tempo is off
(Steady Mobbin, 2026-10-17).  Usage: phrase_offsets.py <track id> [...]  (backend venv)
"""
import sqlite3, sys
from pathlib import Path
import librosa, numpy as np, soundfile as sf
from fabpaths import DB, phrases  # noqa: E402
HOP = 32
conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
conn.row_factory = sqlite3.Row
for tid in map(int, sys.argv[1:]):
    t = conn.execute("select * from tracks where id=?", (tid,)).fetchone()
    bpm, first = float(t["bpm"]), float(t["first_downbeat_s"])
    y, sr = sf.read(Path(t["stems_dir"]) / "drums.wav", dtype="float32"); y = y.mean(axis=1)
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP, aggregate=np.median)
    times = np.arange(len(env)) * HOP / sr
    eighth = 60.0 / bpm / 2
    lags = np.arange(-eighth / 2, eighth / 2, 0.002)
    out = []
    for i, p in enumerate(phrases(t)):
        g = np.arange(p, min(p + 16 * eighth * 2 * 2, len(y) / sr - 0.2), eighth)  # 8 bars = 64 eighths
        g = g[:64]
        if len(g) < 16: continue
        sc = [np.interp(g + l, times, env).sum() for l in lags]
        strength = float(np.max(sc) / (np.mean(sc) + 1e-9))
        out.append(f"{i}:{lags[int(np.argmax(sc))]*1000:+.0f}{'?' if strength < 1.3 else ''}")
    print(tid, t["title"][:30], f"eighth {eighth*1000:.0f} ms |", " ".join(out))
