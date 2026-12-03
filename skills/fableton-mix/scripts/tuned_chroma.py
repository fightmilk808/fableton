"""Pitch classes of a stem with the stem's own tuning taken out: tuned_chroma.py <id>:<stem>:<phrase>[,<phrase>...] [...]

chroma.py assumes A440. A record tuned between two semitones splits its energy across both, which reads as a
cluster. This estimates the tuning offset (in cents) first and prints the chroma on that grid.
"""
import sqlite3, sys
from pathlib import Path
import librosa, numpy as np, soundfile as sf
from fabpaths import DB as _DB, phrases  # noqa: E402

DB = str(_DB)
N = "C C# D D# E F F# G G# A A# B".split()
conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True); conn.row_factory = sqlite3.Row
for arg in sys.argv[1:]:
    tid, stem, phs = arg.split(":")
    t = conn.execute("select * from tracks where id=?", (int(tid),)).fetchone()
    phr = phrases(t); plen = 32 * 60 / float(t["bpm"])
    f = Path(t["stems_dir"]) / f"{stem}.wav"; sr0 = sf.info(str(f)).samplerate
    for i in map(int, phs.split(",")):
        y, sr = sf.read(f, start=int(phr[i] * sr0), frames=int(plen * sr0), dtype="float32"); y = y.mean(axis=1)
        tune = float(librosa.estimate_tuning(y=y, sr=sr))
        c = librosa.feature.chroma_cqt(y=y, sr=sr, tuning=tune, fmin=librosa.note_to_hz("C1"), n_octaves=5 if stem == "bass" else 6).mean(axis=1)
        c = c / c.max(); top = np.argsort(c)[::-1][:4]
        print(f"{tid:>3} {t['title'][:20]:<20} {stem:<6} ph {i:>2}  tuning {tune*100:+4.0f} c  " + "  ".join(f"{N[k]}:{c[k]:.2f}" for k in top))
