"""The built-in audio engine as a backend: the commands the routes send, behind the `Backend` interface.

Which thread runs what:

- A request's thread runs the backend's methods. A load, a pitch change and a fire can wait there for loops to be cut and stretched.
- The engine calls `_changed` and `_meters` with its own lock held, on whichever thread brought the news. With an in-process engine
  that is the thread that sent a command, which may be inside a deck function, holding the deck lock. So those two only map the
  state, emit it, start a timer and set an event: they never call the engine or a deck function, and never wait for a thread that does.
- A tempo change is stretched for on a timer's thread, `tempo_debounce_s` after the last request.
- The mix is saved on a timer's thread, `save_delay_s` after a change.
- One thread, `_catch_up`, registers the loaded slots once `start` has returned, which can mean stretching every one of them, and
  gives the engine what it is owed each time it comes back after having been away.
- `reload_pending` runs on the job worker's thread.

Each of them takes its own thread's database connection (`conn`), a statement at a time, as the routes and the job events do. Whatever
makes loops or changes a cell does it under the deck lock in `decks`, one slot at a time, so a fire, a load or a tempo change that
arrives while the slots are being registered takes its turn after the slot under way.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from fableton.backend import BackendUnavailable
from fableton.config import Settings
from fableton.db import ThreadConnections
from fableton.engine import decks
from fableton.engine.client import NOT_RESPONDING, Engine, EngineUnavailable
from fableton.engine.persist import load_mixer_state, save_mixer_state
from fableton.engine.state import EngineState
from fableton.library.deckfiles import DeckLoadError, pending_slots

log = logging.getLogger(__name__)

QUANTIZE_TO_BEATS = {0: 0, 1: 32, 2: 16, 3: 8, 4: 4, 5: 2, 7: 1}  # Live's `clip_trigger_quantization` value to the engine's beats: off, 8, 4, 2 and 1 bars, a half note, a quarter note
_BEATS_TO_QUANTIZE = {beats: value for value, beats in QUANTIZE_TO_BEATS.items()}
_TRANSPORT = {"start": "start", "stop": "stop_transport", "stop_all": "stop_all"}  # the routes' action to the engine's command
_CLOSED = "The audio engine is closed"
# How long `close` waits for each thread of the backend that is still at work. A thread stops at its next step once the backend is
# closed, but a stretch that is under way cannot be stopped half way: this is long enough for one slot's.
_CLOSE_WAIT_S = 5.0


def _timer(seconds: float, call: Callable[..., None], name: str, *args: object) -> threading.Timer:
    """Call `call(*args)` in `seconds` from now, on a daemon thread of that name."""
    timer = threading.Timer(seconds, call, args)
    timer.name, timer.daemon = name, True
    timer.start()
    return timer


class EngineBackend:
    """Plays through the built-in audio engine.

    Attributes:
        name: "engine".
        slots_table: "engine_slots": the engine's own grid. Live's `slots` is never read or written here.
        engine: The engine's client.
        tempo_debounce_s: How long after the last tempo request the loops are stretched for it.
        save_delay_s: How long after a change the mix is saved.
        restored: Set once the engine has the stored mix and every loaded slot has been registered with it, or marked failed.
            `start` does not wait for that.
    """

    name = "engine"
    slots_table = decks.SLOTS_TABLE
    tempo_debounce_s: float = 0.3
    save_delay_s: float = 1.0

    def __init__(self, settings: Settings, conn: sqlite3.Connection | ThreadConnections, emit: Callable[[dict], None], engine: Engine | None = None):
        """Make the backend. Nothing runs and nothing is emitted until `start`.

        Args:
            settings: `audio_device` is the sound card the engine opens, `recordings_dir` where recordings go.
            conn: The app's `ThreadConnections`, so each thread of the backend uses its own connection; or one connection, as the tests give.
            emit: Called with each websocket message: the state when it changes, the meters, and `slots` when a slot's row was changed behind a client's back.
            engine: An engine made elsewhere, to use in place of one for `settings.audio_device`: a test's in-process engine. It
                reports to this backend from here on.
        """
        self.settings = settings
        self._conn = conn
        self.emit = emit
        self.restored = threading.Event()
        self._lock = threading.Lock()  # guards `_started`, `_closed` and `_save_timer`. Never held while the engine or a deck function is called, so a listener may take it
        self._started = False
        self._closed = False
        self._tempo_lock = threading.Lock()  # guards the three below, and makes one step of noting a tempo and counting its request, and of applying the stored mix. A listener never takes it
        self._generation = 0  # counts the tempo requests: a re-stretch goes on only while its own is the last
        self._tempo_timer: threading.Timer | None = None
        self._owed: float | None = None  # a tempo the engine took and then could not be given the loops for: it is asked for again when the engine is back
        self._save_lock = threading.Lock()  # one save at a time, and none after the one `close` makes. A listener never takes it
        self._save_timer: threading.Timer | None = None
        self._saved: dict | None = None  # the mix as it was last stored by this backend
        self._mix_applied = False  # whether the engine has been given the stored mix. Until it has, the stored one is the mix to keep, and nothing is saved over it
        self._connected = False  # whether the engine's last state said connected. Once the backend is started only `_changed` writes these two
        self._returns = 0  # how often the engine has come back: reported connected after a state that did not
        self._back = threading.Event()  # set for the catch-up thread: by `start`, and when the engine comes back with something owed to it
        self._catching_up: threading.Thread | None = None
        self.engine = Engine(settings.audio_device) if engine is None else engine
        self.engine.listen(self._changed, self._meters)

    @property
    def conn(self) -> sqlite3.Connection:
        """The calling thread's own connection when the app gave its `ThreadConnections`; otherwise the one connection given."""
        return self._conn.get() if isinstance(self._conn, ThreadConnections) else self._conn

    # -- life ------------------------------------------------------------------

    def start(self) -> None:
        """Start the engine and give it the stored mix, then return; the loaded slots are registered behind it, on the catch-up thread.

        Registering a slot whose loops are not in the cache means stretching it, and the app does not wait for that: it answers
        at once, and each slot can be played as soon as it is registered. A slot that is fired before its turn is stretched then,
        ahead of the rest. `restored` is set when all of them are done.

        From here on the engine's state and meters are emitted, and every change has the mix saved `save_delay_s` later. An engine
        that cannot be reached does not stop the app starting: that is logged, and the engine is given the mix and the slots when
        it is back.
        """
        with self._lock:
            if self._started or self._closed:
                return
            self._connected = self.engine.connected
            self._started = True
        try:
            self.engine.start()
        except EngineUnavailable as err:
            log.warning("The audio engine was not started: %s", err)
        self._catching_up = threading.Thread(target=self._catch_up, name="fableton-engine-catch-up", daemon=True)
        self._catching_up.start()
        if self._apply_mix():  # here, not behind: it is only sent, and a client's first change must not be undone by it a moment later
            self._back.set()

    def close(self) -> None:
        """Stop the timers, save the mix one last time, and close the engine: its process is told to quit and waited for.

        A thread of the backend that is at work is waited for. Each stops at its next step, which for one that is in the middle
        of stretching a slot is when that stretch is done.
        """
        with self._lock:
            if self._closed:
                return
            self._closed = True
            save_timer = self._save_timer
        with self._tempo_lock:  # a tempo request that got in first has its timer here by now, and none comes after
            tempo_timer = self._tempo_timer
        for timer in (save_timer, tempo_timer):
            if timer is not None:
                timer.cancel()
        self._back.set()
        try:
            self._save(last=True)
        finally:  # whatever became of the save, the engine does not stay up and no thread stays behind
            self.engine.close()
            for thread in (save_timer, tempo_timer, self._catching_up):
                if thread is not None:
                    thread.join(_CLOSE_WAIT_S)

    def _apply_mix(self) -> bool:
        """Give the engine the stored mix, unless it has it. Returns whether it has it now.

        Whatever stops it is logged and nothing is raised: `start` calls this, and the app starts all the same. It is tried
        again, ahead of the slots, when the engine is back.
        """
        try:
            with self._tempo_lock:  # one at a time; and a tempo request waits for this, while one that came before it is newer than the stored tempo
                if not self._mix_applied:
                    saved = load_mixer_state(self.conn)
                    if saved is not None:
                        if self._generation:
                            saved.pop("tempo", None)
                        self.engine.apply_settings(saved)  # the tempo with it, ahead of the slots: their loops are cut for it
                    self._mix_applied = True
        except EngineUnavailable as err:
            if not self._closed:
                log.warning("The audio engine could not be given the stored mix (%s). It is given it, and the loaded slots, when it is back.", err)
        except Exception:  # noqa: BLE001 - the app starts without its stored mix rather than not at all
            if not self._closed:
                log.exception("Could not give the audio engine the stored mix")
        return self._mix_applied

    def _restore(self) -> None:
        """Register every loaded slot with the engine, after the stored mix if `start` could not give it that. Runs on the catch-up thread.

        `restored` is set when it gets to the end. If it does not, that is logged, once, and it is tried again only when the
        engine comes back after having been away: not at every change the engine reports. Either way the clients are told to
        look at the slots again, since one whose loops could not be made is marked failed.
        """
        if self.restored.is_set() or self._closed or not self._apply_mix():
            return
        began, done = time.monotonic(), False
        try:
            count = self.conn.execute("select count(*) from engine_slots where state = 'ok'").fetchone()[0]
            log.info("Registering %d loaded slots with the audio engine", count)
            decks.restore_slots(self.conn, self.engine)
            done = True
        except EngineUnavailable as err:
            if not self._closed:
                log.warning("The audio engine could not be given the loaded slots (%s). It is given them when it is back.", err)
        except Exception:  # noqa: BLE001 - a slot that was not registered is when it is next loaded or fired: the app goes on
            if not self._closed:
                log.exception("Could not register the loaded slots with the audio engine")
        if self._closed:  # the app is closing: nobody is left to tell
            return
        if done:
            log.info("The loaded slots are with the audio engine: %d registered (%.1f s)", len(self.engine.registered), time.monotonic() - began)
        self.emit({"type": "slots"})
        if done:
            self.restored.set()

    def _catch_up(self) -> None:
        """On a thread of its own from `start` to `close`. Each time it is woken it registers the loaded slots, if that is still to
        do, and asks again for a tempo the engine is owed. `start` wakes it once; after that only the engine coming back does."""
        while True:
            self._back.wait()
            self._back.clear()
            if self._closed:
                return
            try:
                self._restore()
                with self._tempo_lock:
                    if self._owed is not None and not self._closed:
                        self._ask(self._owed)
            except Exception:  # noqa: BLE001 - one round that fails must not be the last: the engine may be owed something again
                if not self._closed:  # the app closing under it is not news
                    log.exception("Could not give the audio engine what it missed")

    # -- what the engine reports -------------------------------------------------

    def _state_json(self, state: EngineState) -> dict:
        """The state message, in the shape both backends send it: Live's fields, filled from the engine's state, then the ones the engine adds."""
        return {
            "type": "live",
            "state": {
                "connected": state.connected,
                "template_ok": True,
                "reason": state.reason,
                "tempo": state.tempo,
                "is_playing": state.is_playing,
                "song_time": state.song_time,
                "quantize": _BEATS_TO_QUANTIZE[state.quantize],
                "recording": state.recording,
                "decks": [asdict(deck) for deck in state.decks],
                "backend": self.name,
                "tempo_target": state.tempo_target,
                "crossfader": state.crossfader,
                "device": state.device,
                "last_recording": state.last_recording,
                "underruns": state.underruns,
            },
        }

    def state_message(self) -> dict:
        """The engine's latest state, as the message a new client gets first."""
        return self._state_json(self.engine.latest())

    def _changed(self, state: EngineState) -> None:
        """The engine's `on_change` listener: emit the state, have the mix saved in a while, and wake the catch-up thread if the
        engine has come back with something owed to it. See the module docstring for what it may not do."""
        if not self._started:
            return
        self.emit(self._state_json(state))
        self._save_later()
        if state.connected and not self._connected:  # it is back, or up for the first time
            self._returns += 1
            if not self.restored.is_set() or self._owed is not None:
                self._back.set()
        self._connected = state.connected

    def _meters(self, frame: dict) -> None:
        """The engine's `on_meters` listener."""
        if self._started:
            self.emit(frame)

    # -- the stored mix ----------------------------------------------------------

    def _save_later(self) -> None:
        """Have the mix saved `save_delay_s` from now, unless a save is on its way already. It only starts a timer, so a listener may call it."""
        with self._lock:
            if self._save_timer is None and not self._closed:
                self._save_timer = _timer(self.save_delay_s, self._save_due, "fableton-mix-save")

    def _save_due(self) -> None:
        with self._lock:
            self._save_timer = None  # first, so that a change made from here on starts the next save, whether or not this one has it
        try:
            self._save()
        except Exception:  # noqa: BLE001 - nobody waits for this thread: it is logged here, and the next change has the mix saved again
            log.exception("Could not save the mix")

    def _save(self, last: bool = False) -> None:
        """Store the mix, if it is not the one stored already. It is taken from `Engine.settings`, which is what was sent to the
        engine: the state a newly started engine process reports begins with the default mix."""
        with self._save_lock:
            if not self._mix_applied or (self._closed and not last):
                return
            mix = self.engine.settings()
            if mix != self._saved:
                save_mixer_state(self.conn, mix)
                self._saved = mix

    # -- decks -------------------------------------------------------------------

    @contextmanager
    def _unavailable(self):
        """Turn an engine that cannot take a command into `BackendUnavailable`, keeping the reason."""
        try:
            yield
        except EngineUnavailable as err:
            raise BackendUnavailable(str(err)) from err

    def _send(self, op: str, **params: object) -> None:
        with self._unavailable():
            self.engine.send(op, **params)

    def load(self, deck: int, scene: int, track_id: int, phrase_index: int = 0, bars: int = 8, pitch: int = 0) -> dict:
        """Put a track's stems on a cell, cut from the phrase, stretched to the session tempo and shifted by `pitch`: see `decks.load_deck`.

        A load that cannot be done raises `DeckLoadError` with the reason. A cell that was loaded keeps what it had and plays on;
        one that was empty or failed is marked failed. Either way the clients are told to look at the slots again.
        """
        with self._unavailable():
            try:
                return decks.load_deck(self.conn, self.engine, deck, scene, track_id, phrase_index, bars, pitch)
            except DeckLoadError:
                self.emit({"type": "slots"})
                raise

    def clear(self, deck: int, scene: int) -> None:
        """Empty a cell, which stops it if it is playing."""
        with self._unavailable():
            decks.clear_slot(self.conn, self.engine, deck, scene)

    def set_pitch(self, deck: int, scene: int, semitones: int) -> None:
        """Shift a loaded cell's stems together (raises ValueError outside -12..12)."""
        with self._unavailable():
            decks.set_pitch(self.conn, self.engine, deck, scene, semitones)

    def fire(self, deck: int, scene: int) -> int:
        """Launch a cell, stretching its loops first if a tempo change has not reached it or its cache has gone. Returns how many stems it has: 0 for an empty slot, for which nothing is sent.

        A slot whose loops cannot be made is marked failed, `DeckLoadError` is raised with the reason, and the clients are told to look at the slots again.
        """
        with self._unavailable():
            try:
                return decks.fire_cell(self.conn, self.engine, deck, scene)
            except DeckLoadError:
                self.emit({"type": "slots"})
                raise

    def stop(self, deck: int, scene: int) -> int:
        """Stop a cell on the next quantize boundary. Returns how many stems it has: 0 for an empty slot, for which nothing is sent."""
        with self._unavailable():
            return decks.stop_cell(self.conn, self.engine, deck, scene)

    def fire_scene(self, scene: int) -> None:
        """Launch a whole scene row on one boundary. A slot whose loops cannot be made is marked failed, and the rest still launch.

        Nothing is raised for such a slot, so the clients are told to look at the slots again after every scene fire.
        """
        with self._unavailable():
            try:
                decks.fire_scene(self.conn, self.engine, scene)
            finally:
                self.emit({"type": "slots"})

    def reload_pending(self, track_id: int) -> None:
        """Reload every slot that holds `track_id` on its full mix, now that its stems are there, keeping the phrase, the length and
        the pitch. A cell that is playing changes to the stems on the next bar line.

        It runs on the job worker's thread, which nothing raised here may end: a slot that cannot be loaded with its stems is
        logged and stays on the full mix, and plays on, as a slot does when the engine cannot be told. Its stems are tried
        again when it is next fired; if they still cannot be made then, that fire marks it failed (`decks.ensure_loops`).
        A separation that ends after the app has closed finds nothing to do.
        """
        if self._closed:
            return
        try:
            rows = pending_slots(self.conn, track_id, self.slots_table)
        except Exception:  # noqa: BLE001 - as below; and silent if it is only that the app closed a moment ago, and its database with it
            if not self._closed:
                log.exception("Could not look for the slots that wait for track %d's stems", track_id)
            return
        changed = False
        for row in rows:
            try:
                decks.load_deck(self.conn, self.engine, row["deck"], row["scene"], track_id, row["phrase_index"], row["bars"], row["pitch"])
            except EngineUnavailable as err:
                log.warning("Track %d's stems were not loaded onto its decks: %s", track_id, err)
                break
            except DeckLoadError as err:  # a loaded slot is left as it was by a load that fails
                log.warning("Cell (%d, %d) stays on the full mix: its stems could not be loaded: %s", row["deck"], row["scene"], err)
                continue
            except Exception:  # noqa: BLE001 - whatever goes wrong with one slot, the job queue goes on
                log.exception("Cell (%d, %d) could not be reloaded with its stems", row["deck"], row["scene"])
                continue
            changed = True
        if changed:
            self.emit({"type": "slots"})

    # -- mixing ------------------------------------------------------------------

    def stem_mute(self, deck: int, stem: int, on: bool) -> None:
        """Mute or unmute one stem of a deck."""
        self._send("stem_mute", deck=deck, stem=stem, on=on)

    def deck_volume(self, deck: int, value: float) -> None:
        """Set a deck's fader, 0.0 to 1.0."""
        self._send("deck_volume", deck=deck, value=value)

    def deck_mute(self, deck: int, on: bool) -> None:
        """Mute or unmute a deck."""
        self._send("deck_mute", deck=deck, on=on)

    def deck_solo(self, deck: int, on: bool) -> None:
        """Solo or unsolo a deck."""
        self._send("deck_solo", deck=deck, on=on)

    def crossfader(self, value: float) -> None:
        """Set the crossfader, 0.0 (decks 1 to 4) to 1.0 (decks 5 to 8)."""
        self._send("crossfader", value=value)

    def quantize(self, value: int) -> None:
        """Set the grid launches wait for, given as Live's `clip_trigger_quantization` value.

        Raises:
            ValueError: the engine has no such grid: it is a triplet, or finer than a quarter note.
        """
        beats = QUANTIZE_TO_BEATS.get(value)
        if beats is None:
            raise ValueError("The engine launches on straight grids: off, 1/4, 1/2, 1, 2, 4 or 8 bars")
        self._send("quantize", beats=beats)

    # -- tempo -------------------------------------------------------------------

    def tempo(self, bpm: float) -> None:
        """Note `bpm` as the tempo that is wanted, at once, and stretch every slot for it once no newer request has come for `tempo_debounce_s`.

        The engine itself changes tempo when it has the loops: on its next bar line, or at once if nothing is playing. Each request
        supersedes the one before, and a re-stretch that is under way for an older one registers nothing more. If the engine goes
        away after the tempo was taken and before it has the loops, the re-stretch runs again when the engine is back.

        Raises:
            ValueError: `bpm` is not a tempo the engine can play, 20 to 999. Nothing is changed.
            BackendUnavailable: there is no engine to take it (it is down, being restarted, not responding, or closed); the
                message is the engine's reason. Nothing is changed: the tempo is not noted.
        """
        with self._tempo_lock:
            if self._closed:
                raise BackendUnavailable(_CLOSED)
            # Noting a tempo is something the client always does, engine or no engine, so the backend looks for itself. There is
            # an engine to take it when the state says connected, or when there is a process to send to whose sound card is not
            # open yet: that one takes every command but a start. A process that has stopped answering is not one to send to:
            # the client refuses it every command, and says so in the state with this reason. (An engine that goes away a
            # moment after this has taken the tempo, and is owed its loops.)
            state = self.engine.latest()
            if not state.connected and (self.engine.pid is None or state.reason == NOT_RESPONDING):
                raise BackendUnavailable(state.reason or "The audio engine is not running")
            self._ask(bpm)

    def _ask(self, bpm: float) -> None:
        """Note the tempo, count the request and start the wait for its re-stretch. Called with the tempo lock held."""
        self.engine.set_tempo_target(bpm)
        self._generation += 1
        self._owed = None
        if self._tempo_timer is not None:
            self._tempo_timer.cancel()
        self._tempo_timer = _timer(self.tempo_debounce_s, self._retempo, "fableton-tempo", float(bpm), self._generation)

    def _retempo(self, bpm: float, generation: int) -> None:
        """Stretch every slot for the tempo of request number `generation`, unless a newer one has come. Runs on its timer's thread."""

        def current() -> bool:
            return generation == self._generation and not self._closed

        if not current():
            return
        returns = self._returns
        try:
            decks.retempo(self.conn, self.engine, bpm, is_current=current)
        except EngineUnavailable as err:  # the tempo that is wanted is now ahead of the engine's
            with self._tempo_lock:
                if not current():
                    return
                self._owed = bpm
            log.warning("The audio engine could not be given its loops for %g BPM (%s). It is given them when it is back.", bpm, err)
            if self._returns != returns:  # it came back in between, and the news of that has been and gone
                self._back.set()
        except Exception:  # noqa: BLE001 - nobody waits for this thread, so what stopped it is logged here; not when that was the app closing
            if not self._closed:
                log.exception("The tempo change to %g BPM failed", bpm)
        finally:
            if not self._closed:
                self.emit({"type": "slots"})  # a slot that could not be stretched is marked failed: the clients look again

    # -- transport and recording -------------------------------------------------

    def transport(self, action: str) -> None:
        """"start" the clock, "stop" it (the cells that were playing stay armed for the next start), or "stop_all": stop every cell on the next quantize boundary.

        Raises:
            BackendUnavailable: the engine cannot take the command, or `action` is none of the three.
        """
        op = _TRANSPORT.get(action)
        if op is None:
            raise BackendUnavailable(f"Unknown transport action {action}")
        self._send(op)

    def record(self, action: str) -> None:
        """"start" recording the master output to a new FLAC in the recordings folder, or "stop": `last_recording` in the state then names the file.

        Raises:
            BackendUnavailable: the engine cannot take the command, the recordings folder cannot be made, or `action` is neither.
        """
        if action == "start":
            folder = self.settings.recordings_dir
            try:
                folder.mkdir(parents=True, exist_ok=True)
            except OSError as err:
                raise BackendUnavailable(f"Can't make the recordings folder: {err}") from err
            self._send("record_start", path=str(folder / f"fableton-{datetime.now():%Y%m%d-%H%M%S}.flac"))
        elif action == "stop":
            self._send("record_stop")
        else:
            raise BackendUnavailable(f"Unknown record action {action}")

    def import_files(self) -> list[Path]:
        """The engine has no set to read files from.

        Raises:
            BackendUnavailable: always.
        """
        raise BackendUnavailable("Pulling files from a Live set needs the Live backend")
