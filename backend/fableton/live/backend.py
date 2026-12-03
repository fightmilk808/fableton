"""Ableton Live as a backend: the commands the routes used to send, behind the `Backend` interface."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

from fableton.backend import BackendUnavailable
from fableton.config import Settings
from fableton.db import ThreadConnections
from fableton.library.deckfiles import DeckLoadError, pending_slots
from fableton.library.ingest import import_from_live
from fableton.live.client import LiveClient, LiveError
from fableton.live.decks import clear_slot, fire_targets, load_deck, set_pitch
from fableton.live.layout import Layout
from fableton.live.mirror import LiveState, Mirror, state_to_json
from fableton.live.session import LiveSession, LiveUnavailable

_TRANSPORT = {"start": "start_playback", "stop": "stop_playback", "stop_all": "stop_all_clips"}
_CLOSE_WAIT_S = 2.0


class LiveBackend:
    """Drives Ableton Live through its remote script.

    Attributes:
        name: "live".
        slots_table: "slots": the cells Live holds clips for.
        client: The Live connection.
        session: The client plus the resolved template layout.
        mirror: Polls Live and emits state changes and meters.
    """

    name = "live"
    slots_table = "slots"

    def __init__(self, settings: Settings, conn: sqlite3.Connection | ThreadConnections, emit: Callable[[dict], None], client: LiveClient | None = None):
        self.settings = settings
        self._conn = conn
        self.emit = emit
        self.client = client or LiveClient(settings.live_host, settings.live_port)
        self.session = LiveSession(self.client)
        self.mirror = Mirror(self.session, on_change=lambda state: emit(self._state_json(state)), on_meters=emit)
        self._stopped = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def conn(self) -> sqlite3.Connection:
        """The calling thread's own connection when the app gave its `ThreadConnections`; otherwise the one connection given."""
        return self._conn.get() if isinstance(self._conn, ThreadConnections) else self._conn

    def start(self) -> None:
        """Poll Live on a daemon thread, one poll every mirror interval."""
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._poll_forever, name="live-mirror", daemon=True)
        self._thread.start()

    def _poll_forever(self) -> None:
        while not self._stopped.is_set():
            self.mirror.tick()
            self._stopped.wait(self.mirror.interval)

    def close(self) -> None:
        """Stop polling and close the Live connection."""
        self._stopped.set()
        self.mirror.stop()
        if self._thread is not None:
            self._thread.join(_CLOSE_WAIT_S)
        self.client.close()

    def _state_json(self, state: LiveState) -> dict:
        message = state_to_json(state)
        message["state"]["backend"] = self.name
        return message

    def state_message(self) -> dict:
        """The latest state, polling once first when Live has not been reached yet."""
        state = self.mirror.latest()
        if not state.connected:
            state = self.mirror.poll_once()
        return self._state_json(state)

    @contextmanager
    def _unavailable(self):
        """Turn a refused Live call into `BackendUnavailable`, keeping the message."""
        try:
            yield
        except (LiveUnavailable, LiveError) as e:
            raise BackendUnavailable(str(e)) from e

    def _write(self, fn: Callable[[Layout], object]):
        """Run `fn(layout)`; a down Live or a refusing Live becomes `BackendUnavailable` (a refusal drops the layout)."""
        try:
            return fn(self.session.require_layout())
        except LiveUnavailable as e:
            raise BackendUnavailable(str(e)) from e
        except LiveError as e:
            self.session.invalidate()
            raise BackendUnavailable(f"Live refused: {e}") from e

    def load(self, deck: int, scene: int, track_id: int, phrase_index: int = 0, bars: int = 8, pitch: int = 0) -> dict:
        with self._unavailable():
            layout = self.session.require_layout()
            result = load_deck(self.conn, self.client, layout, deck, scene, track_id, phrase_index, bars)
            if pitch:
                set_pitch(self.conn, self.client, layout, deck, scene, pitch)
        return result

    def clear(self, deck: int, scene: int) -> None:
        with self._unavailable():
            clear_slot(self.conn, self.client, self.session.require_layout(), deck, scene)

    def set_pitch(self, deck: int, scene: int, semitones: int) -> None:
        with self._unavailable():
            set_pitch(self.conn, self.client, self.session.require_layout(), deck, scene, semitones)

    def _cell(self, deck: int, scene: int, command: str) -> int:
        def run(layout: Layout) -> int:
            targets = fire_targets(self.conn, layout, deck, scene)
            if targets:
                self.client.batch([(command, {"track_index": i, "clip_index": scene}) for i in targets])
            return len(targets)

        return self._write(run)

    def fire(self, deck: int, scene: int) -> int:
        return self._cell(deck, scene, "fire_clip")

    def stop(self, deck: int, scene: int) -> int:
        return self._cell(deck, scene, "stop_clip")

    def fire_scene(self, scene: int) -> None:
        self._write(lambda layout: self.client.send("fire_scene", {"scene_index": scene}))

    def stem_mute(self, deck: int, stem: int, on: bool) -> None:
        self._write(lambda layout: self.client.send("set_track_mute", {"track_index": layout.index(deck, stem), "mute": on}))

    def deck_volume(self, deck: int, value: float) -> None:
        self._write(lambda layout: self.client.batch([("set_track_volume", {"track_index": i, "volume": value}) for i in layout.deck_indices(deck)]))

    def deck_mute(self, deck: int, on: bool) -> None:
        self._write(lambda layout: self.client.batch([("set_track_mute", {"track_index": i, "mute": on}) for i in layout.deck_indices(deck)]))

    def deck_solo(self, deck: int, on: bool) -> None:
        self._write(lambda layout: self.client.batch([("set_track_solo", {"track_index": i, "solo": on}) for i in layout.deck_indices(deck)]))

    def crossfader(self, value: float) -> None:
        self._write(lambda layout: self.client.send("set_crossfader", {"value": value}))

    def tempo(self, bpm: float) -> None:
        self._write(lambda layout: self.client.send("set_tempo", {"tempo": bpm}))

    def quantize(self, value: int) -> None:
        self._write(lambda layout: self.client.send("set_clip_trigger_quantization", {"value": value}))

    def transport(self, action: str) -> None:
        command = _TRANSPORT.get(action)
        if command is None:
            raise ValueError(f"Unknown transport action {action}")
        self._write(lambda layout: self.client.send(command))

    def record(self, action: str) -> None:
        if action == "start":
            self._write(lambda layout: self.client.batch([("set_track_arm", {"track_index": layout.resample, "arm": True}), ("trigger_session_record", {})]))
        elif action == "stop":
            self._write(lambda layout: self.client.batch([("trigger_session_record", {}), ("set_track_arm", {"track_index": layout.resample, "arm": False})]))
        else:
            raise ValueError(f"Unknown record action {action}")

    def reload_pending(self, track_id: int) -> None:
        """Reload every slot holding `track_id` with fewer than four stems, keeping phrase and pitch."""
        rows = pending_slots(self.conn, track_id)
        if not rows:
            return
        try:
            layout = self.session.require_layout()
        except LiveUnavailable:
            return  # the slot stays on the full mix; the next manual load picks up the stems
        for row in rows:
            try:
                load_deck(self.conn, self.client, layout, row["deck"], row["scene"], track_id, row["phrase_index"])
                if row["pitch"]:
                    set_pitch(self.conn, self.client, layout, row["deck"], row["scene"], row["pitch"])
            except (DeckLoadError, LiveUnavailable):
                continue
        self.emit({"type": "slots"})

    def import_files(self) -> list[Path]:
        try:
            return import_from_live(self.client)
        except LiveError as e:
            raise BackendUnavailable(f"Live: {e}") from e
