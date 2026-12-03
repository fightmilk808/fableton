"""Scan watched folders into the tracks table."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
from collections.abc import Callable
from pathlib import Path

AUDIO_EXTS = frozenset({".mp3", ".m4a", ".aac", ".wav", ".aif", ".aiff", ".flac", ".ogg", ".opus"})
_HASH_BYTES = 1024 * 1024


def content_hash(path: Path) -> str:
    """sha1 of the first 1 MiB plus the file size; survives renames and moves."""
    h = hashlib.sha1()
    size = path.stat().st_size
    with path.open("rb") as f:
        h.update(f.read(_HASH_BYTES))
    h.update(str(size).encode())
    return h.hexdigest()


def probe(path: Path) -> dict:
    """Read title, artist and duration with ffprobe; title falls back to the file name."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration:format_tags=title,artist", "-of", "json", str(path)],
        capture_output=True,
        text=True,
    )
    title: str | None = None
    artist: str | None = None
    duration: float | None = None
    if out.returncode == 0 and out.stdout:
        fmt = json.loads(out.stdout).get("format", {})
        tags = {k.lower(): v for k, v in (fmt.get("tags") or {}).items()}
        title = (tags.get("title") or "").strip() or None
        artist = (tags.get("artist") or "").strip() or None
        try:
            duration = float(fmt.get("duration")) if fmt.get("duration") else None
        except (TypeError, ValueError):
            duration = None
    return {"title": title or path.stem, "artist": artist, "duration_s": duration}


def _audio_files(folder: Path) -> list[Path]:
    files: list[Path] = []
    for p in folder.rglob("*"):
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in AUDIO_EXTS:
            files.append(p)
    return sorted(files)


def _insert_track(conn: sqlite3.Connection, h: str, path: Path, source: str = "folder") -> int | None:
    """Insert `path` as a new track; None when another scan added the same content first.

    The folder watcher, a download job and a rescan can all meet the same new file at
    once, so "is it known?" and the insert have to be one statement.
    """
    info = probe(path)
    row = conn.execute(
        "insert into tracks (content_hash, path, title, artist, duration_s, source) values (?, ?, ?, ?, ?, ?)"
        " on conflict (content_hash) do nothing returning id",
        (h, str(path), info["title"], info["artist"], info["duration_s"], source),
    ).fetchone()
    return int(row["id"]) if row else None


def scan_folder(conn: sqlite3.Connection, folder: Path) -> list[int]:
    """Bring the tracks table in line with `folder`; return ids of newly added tracks.

    Known files (by content hash) that moved get their path updated. Files that are
    gone are marked `missing=1`; files that reappear are un-marked.
    """
    folder = Path(folder)
    new_ids: list[int] = []
    seen_hashes: set[str] = set()
    prefix = str(folder) + "/"
    for path in _audio_files(folder):
        h = content_hash(path)
        seen_hashes.add(h)
        row = conn.execute("select id, path, missing from tracks where content_hash = ?", (h,)).fetchone()
        if row is None:
            tid = _insert_track(conn, h, path)
            if tid is not None:
                new_ids.append(tid)
        elif row["path"] != str(path) or row["missing"]:
            conn.execute(
                "update tracks set path = ?, missing = 0, updated_at = strftime('%Y-%m-%dT%H:%M:%fZ','now') where id = ?",
                (str(path), row["id"]),
            )
    for row in conn.execute("select id, path, content_hash, missing from tracks where path like ?", (prefix + "%",)).fetchall():
        if row["content_hash"] in seen_hashes:
            continue
        if not Path(row["path"]).exists() and not row["missing"]:
            conn.execute("update tracks set missing = 1 where id = ?", (row["id"],))
    return new_ids


def add_file(conn: sqlite3.Connection, path: Path, source: str = "folder") -> int | None:
    """Insert one audio file as a track; None when unknown, unreadable or already present."""
    path = Path(path)
    if not path.is_file() or path.suffix.lower() not in AUDIO_EXTS:
        return None
    h = content_hash(path)
    row = conn.execute("select id from tracks where content_hash = ?", (h,)).fetchone()
    if row is not None:
        conn.execute("update tracks set path = ?, missing = 0 where id = ?", (str(path), row["id"]))
        return None
    return _insert_track(conn, h, path, source)


def rescan_watched(conn: sqlite3.Connection) -> list[int]:
    """Scan every watched folder that still exists; return ids of new tracks."""
    new_ids: list[int] = []
    for row in conn.execute("select path from watched_folders order by id").fetchall():
        folder = Path(row["path"])
        if folder.is_dir():
            new_ids += scan_folder(conn, folder)
    return new_ids


def watch(get_conn: Callable[[], sqlite3.Connection], folders: list[Path], on_change: Callable[[list[int]], None]):
    """Rescan a folder whenever something inside it changes. Returns the observer.

    The scans run on the observer's thread, so `get_conn` is called there for a connection
    that thread may use; `on_change` is called there too.
    """
    from watchdog.events import FileSystemEventHandler
    from watchdog.observers import Observer

    class Handler(FileSystemEventHandler):
        def __init__(self, folder: Path):
            self.folder = folder

        def on_any_event(self, event):  # noqa: D102 - watchdog callback
            if event.is_directory or event.event_type not in ("created", "deleted", "moved", "modified", "closed"):
                return
            try:
                on_change(scan_folder(get_conn(), self.folder))
            except Exception:  # noqa: BLE001 - a half-written file must not kill the watcher
                return

    observer = Observer()
    for folder in folders:
        if Path(folder).is_dir():
            observer.schedule(Handler(Path(folder)), str(folder), recursive=True)
    observer.daemon = True
    observer.start()
    return observer
