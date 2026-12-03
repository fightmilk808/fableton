"""Levels for a cue sheet's fader(): every combination of stems, summed as audio, per 8-bar window.

Adding stem powers misreads where two stems share a sound (an 808 kick in both drums and bass): the real sum is up to
3 dB over. Here each library phrase gets two windows (its own 8 bars and the 8 after, as a 16-bar entry plays them) and
each window the RMS of all fifteen stem combinations, measured on the summed audio (mono, dBFS).

Writes {track id: {"title", "bpm", "win": [[{"VDBO": dB, ...}, {...}], ...]}}
Usage (backend venv): levels.py data/mixes/<id>/levels.json <track id> [...]
"""
import itertools
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from fabpaths import DB as _DB, phrases  # noqa: E402

DB = str(_DB)
NAMES = ("vocals", "drums", "bass", "other")
COMBOS = ["".join(c if on else "-" for c, on in zip("VDBO", bits)) for bits in itertools.product((True, False), repeat=4) if any(bits)]


def db(x: np.ndarray) -> float:
    return round(float(20 * np.log10(max(float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0, 1e-6))), 1)


def main() -> None:
    out_path, tracks = Path(sys.argv[1]), [int(a) for a in sys.argv[2:]]
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    for tid in tracks:
        t = conn.execute("select * from tracks where id=?", (tid,)).fetchone()
        plen = 32 * 60 / float(t["bpm"])
        stems = [sf.read(Path(t["stems_dir"]) / f"{s}.wav", dtype="float32")[0].mean(axis=1) for s in NAMES]
        sr = sf.info(str(Path(t["stems_dir"]) / "vocals.wav")).samplerate
        wins = []
        for p in phrases(t):
            pair = []
            for k in (0, 1):
                a, b = int((p + k * plen) * sr), int((p + (k + 1) * plen) * sr)
                seg = [s[a:b] for s in stems]
                n = min(len(s) for s in seg)
                pair.append({c: db(sum(seg[i][:n] for i, ch in enumerate(c) if ch != "-")) if n else -120.0 for c in COMBOS})
            wins.append(pair)
        out[str(tid)] = {"title": t["title"], "bpm": float(t["bpm"]), "win": wins}
        print(tid, t["title"][:40], len(wins), "phrases")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(out_path, "w"))


if __name__ == "__main__":
    main()
