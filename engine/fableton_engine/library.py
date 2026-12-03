"""Read tracks and their stems from a Fableton library (data/fableton.db), read-only."""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from . import dsp

STEMS = ("vocals", "drums", "bass", "other")


class Library:
    def __init__(self, repo: str | os.PathLike):
        self.repo = Path(repo).expanduser()
        db = self.repo / "data" / "fableton.db"
        if not db.exists():
            raise FileNotFoundError(f"no library at {db}")
        self.db = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        self.db.row_factory = sqlite3.Row

    def row(self, track_id: int) -> sqlite3.Row:
        r = self.db.execute("select * from tracks where id=?", (int(track_id),)).fetchone()
        if r is None:
            raise KeyError(f"track {track_id} is not in the library")
        return r

    def name(self, track_id: int) -> str:
        r = self.row(track_id)
        return f"{r['artist']} - {r['title']}" if r["artist"] else r["title"]

    def stem_dir(self, track_id: int) -> Path:
        """The track's stem folder. stems_dir may be absolute, repo-relative or data-relative; a library moved from
        another machine falls back to data/stems/<content hash>."""
        r = self.row(track_id)
        cands = []
        if r["stems_dir"]:
            d = r["stems_dir"]
            cands += [Path(d), self.repo / d, self.repo / "data" / d, self.repo / "data" / "stems" / Path(d).name]
        if r["content_hash"]:
            cands.append(self.repo / "data" / "stems" / r["content_hash"].replace(":", "_").replace("/", "_"))
        for c in cands:
            if (c / "drums.wav").exists():
                return c
        raise FileNotFoundError(f"no stems on disk for track {track_id} ({self.name(track_id)})")

    def stem(self, track_id: int, kind: str, start: float | None = None, dur: float | None = None):
        p = self.stem_dir(track_id) / f"{kind}.wav"
        return dsp.load(str(p), start, dur) if p.exists() else None

    def stems(self, track_id: int) -> dict:
        st = {k: self.stem(track_id, k) for k in STEMS}
        n = min(len(v) for v in st.values() if v is not None)
        return {k: (v[:n] if v is not None else None) for k, v in st.items()}

    def ready(self) -> list[sqlite3.Row]:
        return self.db.execute("select * from tracks where stems_state='ready' and analysis_state='ready' "
                               "order by bpm").fetchall()
