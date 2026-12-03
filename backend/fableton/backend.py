"""What the API routes call to make sound: one interface, one class per way of doing it."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from fableton.library.deckfiles import DeckLoadError

__all__ = ["Backend", "BackendUnavailable", "DeckLoadError"]


class BackendUnavailable(Exception):
    """A command was refused; the message is the reason shown to the user (the routes answer 409)."""


class Backend(Protocol):
    """The sound-making side of the app. Methods may block; the routes run them on worker threads.

    Failures are `BackendUnavailable` (the backend cannot act right now) or `DeckLoadError`
    (this slot cannot be loaded or launched); both carry the reason to show.

    Attributes:
        name: "live" or "engine".
        slots_table: The table this backend keeps its loaded cells in, and the one the slot listing reads while it runs: "slots"
            for Live, "engine_slots" for the engine. Each backend reads and writes only its own, so what is loaded on one does
            not appear on the other. It is a constant of the class, never taken from a request.
    """

    name: str
    slots_table: str

    def start(self) -> None:
        """Begin keeping the state fresh and emitting changes."""

    def close(self) -> None:
        """Stop everything `start` began and release the connection or the sound card."""

    def state_message(self) -> dict:
        """The websocket message a new client gets first: {"type": "live", "state": {..., "backend": name}}."""

    def load(self, deck: int, scene: int, track_id: int, phrase_index: int = 0, bars: int = 8, pitch: int = 0) -> dict:
        """Put a track's stems on a cell; returns {"deck", "scene", "track_id", "stems_loaded", "pending_stems"}."""

    def clear(self, deck: int, scene: int) -> None:
        """Empty a cell."""

    def set_pitch(self, deck: int, scene: int, semitones: int) -> None:
        """Transpose a loaded cell (raises ValueError outside -12..12)."""

    def fire(self, deck: int, scene: int) -> int:
        """Launch a cell; returns how many clips or stems were acted on."""

    def stop(self, deck: int, scene: int) -> int:
        """Stop a cell; returns how many clips or stems were acted on."""

    def fire_scene(self, scene: int) -> None:
        """Launch a whole scene row."""

    def stem_mute(self, deck: int, stem: int, on: bool) -> None:
        """Mute or unmute one stem of a deck."""

    def deck_volume(self, deck: int, value: float) -> None:
        """Set a deck's volume, 0.0 to 1.0."""

    def deck_mute(self, deck: int, on: bool) -> None:
        """Mute or unmute every stem of a deck."""

    def deck_solo(self, deck: int, on: bool) -> None:
        """Solo or unsolo a deck."""

    def crossfader(self, value: float) -> None:
        """Set the crossfader, 0.0 to 1.0."""

    def tempo(self, bpm: float) -> None:
        """Set the tempo."""

    def quantize(self, value: int) -> None:
        """Set the launch quantization (Live's `clip_trigger_quantization` value; raises ValueError for a grid the backend does not have)."""

    def transport(self, action: str) -> None:
        """"start", "stop" or "stop_all"."""

    def record(self, action: str) -> None:
        """"start" or "stop" recording the resample bus."""

    def reload_pending(self, track_id: int) -> None:
        """Reload every cell holding this track with fewer than four stems, keeping phrase and pitch."""

    def import_files(self) -> list[Path]:
        """Audio files behind the open set, for the library (the Live backend reads them from Live)."""
