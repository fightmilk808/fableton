"""Putting a track's stems onto a deck in Live, and keeping `slots` honest.

Every clip is an exact power-of-two bar slice (see `library/slices.py`): Live snaps short
imports to a power-of-two beat count, so an exact 8-bar file always plays in time.
"""

from __future__ import annotations

import re
import sqlite3
import threading
from pathlib import Path

from fableton.jobs import enqueue
from fableton.library.deckfiles import PHRASE_BARS, PITCH_RANGE, DeckLoadError, pending_slots  # noqa: F401 - these live there now, shared with the engine's decks, and are still offered from here under the names they had
from fableton.library.deckfiles import phrase_start as _phrase_start  # noqa: F401
from fableton.library.deckfiles import prepare_files as _prepare_files
from fableton.library.deckfiles import sources as _sources  # noqa: F401
from fableton.live.client import LiveBatchError, LiveClient, LiveError
from fableton.live.layout import STEMS, Layout

WARP_MODE_COMPLEX_PRO = 6
NAME_MAX = 60
_CONTROL = re.compile(r"[\x00-\x1f\x7f]+")
_CAMELOT_COLORS = {1: 13, 2: 14, 3: 15, 4: 16, 5: 17, 6: 18, 7: 19, 8: 20, 9: 21, 10: 22, 11: 23, 12: 24}
_GREY = 69
_LOAD_LOCK = threading.Lock()  # one deck load at a time, from any thread or client


def phrase_to_clip_beats(start_s: float, end_s: float, clip_length_beats: float, file_duration_s: float) -> tuple[float, float]:
    """Map file seconds onto clip beats linearly, clamped to the clip (used for whole-file clips)."""
    if file_duration_s <= 0 or clip_length_beats <= 0:
        return (0.0, max(0.0, clip_length_beats))
    scale = clip_length_beats / file_duration_s
    start = min(max(0.0, start_s * scale), clip_length_beats)
    end = min(max(start, end_s * scale), clip_length_beats)
    return (start, end)


def clip_name(title: str, stem: str) -> str:
    """`<title> · <Stem>`, control characters replaced, capped at 60 characters."""
    clean = _CONTROL.sub(" ", title).strip()
    suffix = f" · {stem}"
    room = NAME_MAX - len(suffix)
    if len(clean) > room:
        clean = clean[: room - 1].rstrip() + "…"
    return clean + suffix


def camelot_color(camelot: str | None) -> int:
    """A Live colour index per Camelot number; grey when unknown."""
    if not camelot:
        return _GREY
    m = re.match(r"^(1[0-2]|[1-9])[AB]$", camelot.strip().upper())
    return _CAMELOT_COLORS[int(m.group(1))] if m else _GREY


def _require_layout(layout: Layout | None) -> Layout:
    if layout is None:
        raise DeckLoadError("Live template not found: open the Fableton set")
    return layout


def _delete_clips(client: LiveClient, indices: list[int], scene: int) -> None:
    """Delete clips in one trip; fall back to one by one if a slot turns out empty."""
    if not indices:
        return
    try:
        client.batch([("delete_clip", {"track_index": idx, "clip_index": scene}) for idx in indices])
    except LiveBatchError as e:
        for idx in indices[e.completed + 1 :]:
            try:
                client.send("delete_clip", {"track_index": idx, "clip_index": scene})
            except LiveError:
                continue
    except LiveError:
        for idx in indices:
            try:
                client.send("delete_clip", {"track_index": idx, "clip_index": scene})
            except LiveError:
                continue


def _loaded_indices(conn: sqlite3.Connection, layout: Layout, deck: int, scene: int) -> list[int]:
    row = conn.execute("select stems_loaded from slots where deck = ? and scene = ?", (deck, scene)).fetchone()
    if row is None:
        return []
    return layout.deck_indices(deck)[: int(row["stems_loaded"])]


def load_deck(conn: sqlite3.Connection, client: LiveClient, layout: Layout | None, deck: int, scene: int, track_id: int, phrase_index: int = 0, bars: int = PHRASE_BARS) -> dict:
    """Load a track onto `deck`/`scene`: stem slices (`bars` long, a power of two), warped, named, coloured.

    Three Live round trips: delete what the slot held, create all clips, set their
    properties. On any Live failure the clips created in this call are deleted again,
    the slot is marked failed, and DeckLoadError is raised. Loads are serialized.

    Returns:
        {"deck", "scene", "track_id", "stems_loaded", "pending_stems"}.
    """
    layout = _require_layout(layout)
    track = conn.execute("select * from tracks where id = ?", (track_id,)).fetchone()
    if track is None:
        raise DeckLoadError(f"No track {track_id}")
    if track["missing"]:
        raise DeckLoadError(f"File is missing: {Path(track['path']).name}")
    files, pending = _prepare_files(track, phrase_index, bars)
    indices = layout.deck_indices(deck)
    color = camelot_color(track["camelot"])
    with _LOAD_LOCK:
        _delete_clips(client, _loaded_indices(conn, layout, deck, scene), scene)
        created: list[int] = []
        try:
            targets = [(indices[stem], path) for stem, path in files]
            try:
                client.batch([("create_audio_clip", {"track_index": idx, "clip_index": scene, "path": str(path)}) for idx, path in targets], timeout=60.0)
                created = [idx for idx, _ in targets]
            except LiveBatchError as e:
                created = [idx for idx, _ in targets[: e.completed]]
                raise
            setters: list[tuple[str, dict]] = []
            for stem, _ in files:
                idx = indices[stem]
                setters += [
                    ("set_clip_audio", {"track_index": idx, "clip_index": scene, "warping": True, "warp_mode": WARP_MODE_COMPLEX_PRO}),
                    ("set_clip_name", {"track_index": idx, "clip_index": scene, "name": clip_name(track["title"], STEMS[stem])}),
                    ("set_clip_color", {"track_index": idx, "clip_index": scene, "color_index": color}),
                ]
            client.batch(setters)
        except LiveError as e:
            _delete_clips(client, created, scene)
            conn.execute(
                "insert into slots (deck, scene, track_id, phrase_index, state, stems_loaded) values (?, ?, ?, ?, 'failed', 0) on conflict(deck, scene) do update set track_id = excluded.track_id, phrase_index = excluded.phrase_index, state = 'failed', stems_loaded = 0",
                (deck, scene, track_id, phrase_index),
            )
            raise DeckLoadError(str(e)) from e
        conn.execute(
            "insert into slots (deck, scene, track_id, phrase_index, pitch, state, stems_loaded) values (?, ?, ?, ?, 0, 'ok', ?) on conflict(deck, scene) do update set track_id = excluded.track_id, phrase_index = excluded.phrase_index, pitch = 0, state = 'ok', stems_loaded = excluded.stems_loaded",
            (deck, scene, track_id, phrase_index, len(files)),
        )
    if pending:
        conn.execute("update tracks set stems_state = 'queued' where id = ? and stems_state in ('none', 'failed')", (track_id,))
        enqueue(conn, "separate", track_id=track_id)
    return {"deck": deck, "scene": scene, "track_id": track_id, "stems_loaded": len(files), "pending_stems": pending}


def fire_targets(conn: sqlite3.Connection, layout: Layout, deck: int, scene: int) -> list[int]:
    """Track indices that actually hold clips for this slot; [] when empty.

    Raises:
        DeckLoadError: the slot's last load failed; it must be reloaded first.
    """
    row = conn.execute("select state, stems_loaded from slots where deck = ? and scene = ?", (deck, scene)).fetchone()
    if row is None:
        return []
    if row["state"] == "failed":
        raise DeckLoadError("This deck's last load failed. Reload it before launching.")
    return layout.deck_indices(deck)[: int(row["stems_loaded"])]


def clear_slot(conn: sqlite3.Connection, client: LiveClient, layout: Layout | None, deck: int, scene: int) -> None:
    """Remove the slot's clips from Live and its row from `slots`."""
    layout = _require_layout(layout)
    with _LOAD_LOCK:
        _delete_clips(client, _loaded_indices(conn, layout, deck, scene) or layout.deck_indices(deck), scene)
        conn.execute("delete from slots where deck = ? and scene = ?", (deck, scene))


def set_pitch(conn: sqlite3.Connection, client: LiveClient, layout: Layout | None, deck: int, scene: int, semitones: int) -> None:
    """Transpose the slot's loaded stems together, within -12..12 semitones, in one trip."""
    if not -PITCH_RANGE <= semitones <= PITCH_RANGE:
        raise ValueError(f"Pitch must be between -{PITCH_RANGE} and {PITCH_RANGE} semitones")
    layout = _require_layout(layout)
    indices = _loaded_indices(conn, layout, deck, scene)
    if not indices:
        return
    client.batch([("set_clip_audio", {"track_index": idx, "clip_index": scene, "pitch_coarse": int(semitones)}) for idx in indices])
    conn.execute("update slots set pitch = ? where deck = ? and scene = ?", (semitones, deck, scene))
