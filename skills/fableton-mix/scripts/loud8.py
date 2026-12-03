"""Vocal stem level over its loudest 8 s inside a phrase: loud8.py <out.json> <id>:<phrase>[,<phrase>...] [...]

levels.json averages a phrase, so a line that fills half of it reads 3 dB low. A sung line is levelled on its
loudest 8 s (the fine-tuning notes put rock vocals at -19 on that measure).
"""
import json, sqlite3, sys
from pathlib import Path
import numpy as np, soundfile as sf
from fabpaths import DB as _DB, phrases  # noqa: E402

DB = str(_DB)
conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True); conn.row_factory = sqlite3.Row
out = {}
for arg in sys.argv[2:]:
    tid, phs = arg.split(":")
    t = conn.execute("select * from tracks where id=?", (int(tid),)).fetchone()
    phr = phrases(t); plen = 32 * 60 / float(t["bpm"])
    f = Path(t["stems_dir"]) / "vocals.wav"; sr = sf.info(str(f)).samplerate
    for i in map(int, phs.split(",")):
        y, _ = sf.read(f, start=int(phr[i] * sr), frames=int(plen * sr), dtype="float32"); m = y.mean(axis=1) ** 2
        n = min(len(m), 8 * sr); c = np.concatenate([[0.0], np.cumsum(m, dtype=np.float64)])
        v = round(float(10 * np.log10(max((c[n:] - c[:-n]).max() / n, 1e-12))), 1)
        out.setdefault(tid, {})[str(i)] = v
        print(f"{tid} {t['title'][:24]:<24} ph {i:>2}  loudest 8 s {v:6.1f} dBFS")
json.dump(out, open(sys.argv[1], "w"), indent=1)
