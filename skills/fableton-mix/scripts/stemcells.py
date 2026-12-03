"""Stem level every two beats of every library phrase: stemcells.py <track id> [...]

levels.json averages over the phrase, so a phrase that is half groove and half near-silence looks full.
This prints 16 cells per phrase per stem (dBFS RMS, '..' under -45) so holes and section changes show.
"""
import sqlite3, sys
from pathlib import Path
import numpy as np, soundfile as sf

from fabpaths import DB as _DB, phrases  # noqa: E402

DB = str(_DB)
conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True); conn.row_factory = sqlite3.Row
for tid in map(int, sys.argv[1:]):
    t = conn.execute("select * from tracks where id=?", (tid,)).fetchone()
    beat = 60 / float(t["bpm"]); phr = phrases(t)
    stems = {s: sf.read(Path(t["stems_dir"]) / f"{s}.wav", dtype="float32") for s in ("vocals", "drums", "bass", "other")}
    print(f"== {tid} {t['title'][:40]} {t['bpm']:.2f} BPM")
    for i, p in enumerate(phr):
        for s, (y, sr) in stems.items():
            cells = []
            for c in range(16):
                seg = y[int((p + c * 2 * beat) * sr): int((p + (c + 1) * 2 * beat) * sr)]
                v = 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9) if seg.size else -99
                cells.append(" .." if v < -45 else f"{v:3.0f}")
            print(f"  {i:>2} {s[0].upper()} " + "".join(cells[:4]) + " |" + "".join(cells[4:8]) + " |" + "".join(cells[8:12]) + " |" + "".join(cells[12:]))
