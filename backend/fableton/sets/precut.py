"""Cut every slice a plan needs ahead of time, into the cache files the deck loader uses."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from fableton.library.separate import STEM_FILES
from fableton.library.slices import phrase_slice, slice_path
from fableton.sets.plan import entry


def precut(plan, db_path: Path, force: set[int] | None = None) -> tuple[int, int]:
    """Cut the slices for `plan`. Returns (cut, reused).

    Raises:
        RuntimeError: a track in the plan has no stems yet.
    """
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    force = force or set()
    need = sorted({(a["track"], *entry(ph)) for a in plan.APPEARANCES if "track" in a for ph in a["phrases"]})
    made = reused = 0
    for tid, idx, bars in need:
        t = conn.execute("select * from tracks where id = ?", (tid,)).fetchone()
        if t is None or t["stems_state"] != "ready":
            raise RuntimeError(f"track {tid} has no stems yet")
        phrases = json.loads(t["phrase_s"])
        base = Path(t["stems_dir"])
        for name in STEM_FILES:
            dst = slice_path(base, idx, Path(name).stem, bars)
            if tid not in force and dst.exists() and dst.stat().st_mtime >= (base / name).stat().st_mtime:
                reused += 1
                continue
            phrase_slice(base / name, dst, float(phrases[idx]), float(t["bpm"]), bars)
            made += 1
    return made, reused
