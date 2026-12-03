"""Demucs separation job: four stems per track, cached under data/stems/<hash>/."""

from __future__ import annotations

import shutil
import sqlite3
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

MODEL = "htdemucs_ft"
DEVICE = "mps"
MAX_SEPARATE_S = 1200
OVER_LENGTH_MESSAGE = "Over 20 minutes, not separated"
STEM_FILES = ("vocals.wav", "drums.wav", "bass.wav", "other.wav")
_ERROR_TAIL = 500

Runner = Callable[..., subprocess.CompletedProcess]


def build_command(src: Path, out_dir: Path) -> list[str]:
    """The demucs invocation: 4 stems, htdemucs_ft, on the Apple GPU."""
    return [sys.executable, "-m", "demucs", "-n", MODEL, "-d", DEVICE, "-o", str(out_dir), str(src)]


def run_separate_job(conn: sqlite3.Connection, track_id: int, stems_dir: Path, runner: Runner = subprocess.run) -> None:
    """Separate one track; `stems_state` ends as ready or failed with a reason."""
    row = conn.execute("select id, path, content_hash, duration_s from tracks where id = ?", (track_id,)).fetchone()
    if row is None:
        return

    def fail(message: str) -> None:
        conn.execute("update tracks set stems_state = 'failed', error = ? where id = ?", (message[-_ERROR_TAIL:], track_id))

    if row["duration_s"] is not None and row["duration_s"] > MAX_SEPARATE_S:
        fail(OVER_LENGTH_MESSAGE)
        return
    src = Path(row["path"])
    if not src.exists():
        fail(f"File not found: {src.name}")
        return
    conn.execute("update tracks set stems_state = 'running' where id = ?", (track_id,))
    target = stems_dir / row["content_hash"]
    with tempfile.TemporaryDirectory(prefix="fableton-demucs-") as tmp:
        out_dir = Path(tmp)
        try:
            result = runner(build_command(src, out_dir), capture_output=True, text=True)
        except OSError as e:
            fail(f"Could not start demucs: {e}")
            return
        if result.returncode != 0:
            tail = (result.stderr or result.stdout or "").strip().splitlines()
            fail("demucs failed: " + " ".join(tail[-5:]) if tail else "demucs failed")
            return
        produced = out_dir / MODEL / src.stem
        missing = [name for name in STEM_FILES if not (produced / name).exists()]
        if missing:
            fail(f"demucs produced no {', '.join(missing)}")
            return
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)
        for name in STEM_FILES:
            shutil.move(str(produced / name), str(target / name))
    conn.execute(
        "update tracks set stems_state = 'ready', stems_dir = ?, error = null, updated_at = strftime('%Y-%m-%dT%H:%M:%fZ','now') where id = ?",
        (str(target), track_id),
    )
