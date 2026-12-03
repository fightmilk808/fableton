"""What a deck load needs whichever backend plays it: the files to load, the phrase slices cut from them, and the slots still waiting for stems.

`live/decks.py` and `engine/decks.py` both build on this, and neither imports the other. Each backend keeps its slots in a table
of its own (`slots` is Live's, `engine_slots` the engine's); the one statement here that reads slots is told which.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import soundfile as sf

from fableton.library.separate import STEM_FILES
from fableton.library.slices import SR, SliceError, phrase_slice, slice_path

PHRASE_BARS = 8
PITCH_RANGE = 12
_counted: dict[Path, tuple[int, int, int]] = {}  # per file: its modification time and its size when its frames were counted, and the count


class DeckLoadError(Exception):
    """A deck load could not be done; the message is the reason shown to the user."""


def slice_frames(bpm: float, bars: int) -> int:
    """How many frames a slice of `bars` bars at `bpm` holds: what `slices.phrase_slice` writes."""
    return round(bars * 4 * 60.0 / bpm * SR)


def frames_and_date(path: Path) -> tuple[int, int] | None:
    """How many frames an audio file holds and when it was last written (in ns), or None if it is not there or cannot be read.

    The file's header is read once for each version of it: the count is kept with the file's modification time and size, and
    asking again costs one `stat`.
    """
    try:
        stat = path.stat()
        seen = _counted.get(path)
        if seen is not None and seen[:2] == (stat.st_mtime_ns, stat.st_size):
            return seen[2], stat.st_mtime_ns
        frames = sf.info(path).frames
    except (sf.SoundFileError, OSError):
        return None
    _counted[path] = (stat.st_mtime_ns, stat.st_size, frames)
    return frames, stat.st_mtime_ns


def frame_count(path: Path) -> int | None:
    """How many frames an audio file holds, or None if it is not there or cannot be read. See `frames_and_date`."""
    found = frames_and_date(path)
    return None if found is None else found[0]


def phrase_start(track: sqlite3.Row, phrase_index: int) -> tuple[float, int]:
    """Where a phrase of the track starts.

    Returns:
        The start in seconds, and `phrase_index` held to the phrases the track has (0 for a track with none found).
    """
    phrases = json.loads(track["phrase_s"]) if track["phrase_s"] else [0.0]
    phrase_index = max(0, min(phrase_index, len(phrases) - 1))
    return float(phrases[phrase_index]), phrase_index


def sources(track: sqlite3.Row) -> tuple[list[tuple[int, str, Path]], bool]:
    """The files a deck loads for the track: its four stems once they are ready, its full mix as stem 0 until then.

    Returns:
        `(stem index, label, source file)` for each, the label being the stem's name or `mix`; and whether stems are still pending.
    """
    if track["stems_state"] == "ready" and track["stems_dir"]:
        base = Path(track["stems_dir"])
        return [(i, Path(name).stem, base / name) for i, name in enumerate(STEM_FILES)], False
    return [(0, "mix", Path(track["path"]))], True


def mix_cache_dir(track: sqlite3.Row) -> Path:
    """Where what is cut from a track's own file is kept while it has no stems folder: beside the file, under `.fableton/<content hash>`."""
    return Path(track["path"]).parent / ".fableton" / track["content_hash"]


def cache_dir(track: sqlite3.Row) -> Path:
    """Where a track's slices, and whatever else is made from them, are kept: its stems folder once it has one, `mix_cache_dir` until then."""
    return Path(track["stems_dir"]) if track["stems_dir"] else mix_cache_dir(track)


def prepare_files(track: sqlite3.Row, phrase_index: int, bars: int = PHRASE_BARS) -> tuple[list[tuple[int, Path]], bool]:
    """Cut (or reuse) the slices for a phrase (`bars` long): one for each of the track's `sources`, in `cache_dir`.

    A slice is reused if it is there, no older than its source, and the length its bars come to at the track's tempo; one cut
    when the track was thought to have another tempo is not, and is cut again under the same name. A slice cut from a phrase
    that has since moved, at a tempo that has not changed, cannot be told from a good one and is reused. A track with no tempo
    has no grid to cut on: its sources come back as they are.

    Returns:
        `(stem index, file)` for each source, and whether stems are still pending.

    Raises:
        DeckLoadError: a source file is missing (the message names it), or a slice cannot be cut.
    """
    srcs, pending = sources(track)
    for _, _, src in srcs:
        if not src.exists():
            raise DeckLoadError(f"File not found: {src.name}")
    bpm = float(track["bpm"] or 0.0)
    if bpm <= 0:
        return [(stem, src) for stem, _, src in srcs], pending  # no grid: whole file
    start_s, phrase_index = phrase_start(track, phrase_index)
    folder = cache_dir(track)
    out: list[tuple[int, Path]] = []
    for stem, label, src in srcs:
        dst = slice_path(folder, phrase_index, label, bars)
        if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime or frame_count(dst) != slice_frames(bpm, bars):
            try:
                phrase_slice(src, dst, start_s, bpm, bars)
            except SliceError as e:
                raise DeckLoadError(str(e)) from e
        out.append((stem, dst))
    return out, pending


def pending_slots(conn: sqlite3.Connection, track_id: int, table: str = "slots") -> list[sqlite3.Row]:
    """Slots holding this track with fewer than four stems, to refresh once stems exist: `deck`, `scene`, `phrase_index`, `bars` and `pitch` of each.

    Args:
        table: The slot table of the backend that asks: `slots`, which is Live's, unless the engine gives its own. It goes into
            the statement as it is, so it is only ever a backend's own constant, never anything a client sent.
    """
    return conn.execute(f"select deck, scene, phrase_index, bars, pitch from {table} where track_id = ? and state = 'ok' and stems_loaded < 4", (track_id,)).fetchall()
