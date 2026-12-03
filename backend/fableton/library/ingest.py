"""Getting tracks in from links and from the open Live set."""

from __future__ import annotations

import sqlite3
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from fableton.jobs import enqueue
from fableton.library.scan import add_file, scan_folder
from fableton.live.client import LiveClient

Runner = Callable[..., subprocess.CompletedProcess]
_ERROR_TAIL = 500


def classify_url(url: str) -> Literal["spotify", "other", "search"]:
    """Spotify links and plain search text go to spotdl, other links to yt-dlp."""
    u = url.strip().lower()
    if "open.spotify.com" in u or u.startswith("spotify:"):
        return "spotify"
    if u.startswith(("http://", "https://")):
        return "other"
    return "search"


def download_command(url: str, out_dir: Path) -> list[str]:
    """Argument list (never a shell string) that downloads `url` (or a search) into `out_dir`."""
    if classify_url(url) in ("spotify", "search"):
        return ["spotdl", "download", url, "--output", str(out_dir / "{artist} - {title}.{output-ext}")]
    return ["yt-dlp", "-x", "--audio-format", "m4a", "--no-playlist", "-o", str(out_dir / "%(title)s.%(ext)s"), url]


def run_download_job(conn: sqlite3.Connection, job: dict[str, Any], downloads_dir: Path, runner: Runner = subprocess.run) -> None:
    """Download, scan the downloads folder, tag new rows as links, queue analysis.

    Raises:
        RuntimeError: the tool is missing or exited non-zero (message carries its output).
    """
    url = str((job.get("payload") or {}).get("url", "")).strip()
    if not url:
        raise RuntimeError("No URL in download job")
    downloads_dir.mkdir(parents=True, exist_ok=True)
    cmd = download_command(url, downloads_dir)
    try:
        result = runner(cmd, capture_output=True, text=True)
    except FileNotFoundError:
        raise RuntimeError(f"{cmd[0]} is not installed") from None
    if result.returncode != 0:
        tail = (result.stderr or result.stdout or "").strip()[-_ERROR_TAIL:]
        raise RuntimeError(f"{cmd[0]} failed: {tail}")
    new_ids = scan_folder(conn, downloads_dir)
    for tid in new_ids:
        conn.execute("update tracks set source = 'link', source_ref = ? where id = ?", (url, tid))
        enqueue(conn, "analyze", track_id=tid)
        enqueue(conn, "separate", track_id=tid)


def add_live_files(conn: sqlite3.Connection, paths: list[Path]) -> list[int]:
    """Insert just these files (no folder scan) as `live` tracks; returns new ids."""
    added: list[int] = []
    for p in paths:
        tid = add_file(conn, p, source="live")
        if tid is not None:
            added.append(tid)
    return added


def import_from_live(client: LiveClient) -> list[Path]:
    """Distinct source files behind the open set's session and arrangement audio clips, sorted."""
    snap = client.send("get_session_snapshot")
    audio = [t["index"] for t in snap.get("tracks", []) if t.get("type") == "audio"]
    seen: dict[str, None] = {}
    for idx in audio:
        info = client.send("get_track_info", {"track_index": idx})
        for slot in info.get("clip_slots", []):
            if not slot.get("has_clip"):
                continue
            clip = client.send("get_clip_info", {"track_index": idx, "clip_index": slot["index"]})
            path = clip.get("file_path") if clip.get("is_audio_clip", True) else None
            if path:
                seen.setdefault(path)
        arr = client.send("get_arrangement_clips", {"track_index": idx})
        for clip in arr.get("clips", []) if isinstance(arr, dict) else []:
            if clip.get("file_path"):
                seen.setdefault(clip["file_path"])
    return sorted(Path(p) for p in seen)
