"""The backend's handle on the audio engine: it starts the engine process, sends it commands, keeps its latest state, and brings it back when it dies or goes silent."""

from __future__ import annotations

import logging
import multiprocessing
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import fields, replace
from pathlib import Path

from fableton.engine.mixer import BLOCK, Cell, bar_samples
from fableton.engine.process import ALIVE_S, NULL_DEVICE, RECORD_CLOSE_S, STARTS, Core, problem, run
from fableton.engine.state import DECKS, STEMS, DeckState, EngineState, meters_frame

log = logging.getLogger(__name__)

WATCH_S = 0.1  # how often the watcher looks at the engine process
RESTART_S = 0.25  # how long a dead process stays down before the next one is started
RESTART_MAX_S = 5.0  # that wait doubles, up to this, each time a process dies before it has got through a try at its sound card (or, with no card to try, before it has reported anything)
QUIT_S = RECORD_CLOSE_S + 1.0  # how long a process that was told to quit, or has hung up, is given before it is terminated: long enough for it to finish a recording
SILENT_S = 3.0  # a live process that has reported no state for this long is not responding: commands are refused until it reports again
HUNG_S = 10.0  # and one that has reported none for this long is killed and replaced
# The process reports from inside a long load too, between files, every `ALIVE_S`. So silence is one read or one call that makes no
# progress, not a load that takes a while: that holds as long as the keep-alive comes several times within `SILENT_S`.
assert 4 * ALIVE_S <= SILENT_S < HUNG_S
# Opening a sound card is one call that can take a long time and nothing can be reported from inside it, so the process says that it
# is about to (a state marked `opening`). While that is the last thing heard from it, its silence is put down to the open for this
# long; only what comes after counts towards the two times above. A process that has not said anything yet gets the same: it is
# still starting, which on a machine with all its cores busy has been seen to take over 5 s.
OPENING_S = 60.0
# The watcher sleeps `WATCH_S` between looks. If it finds far more than that has gone by, this process was itself stopped (a
# debugger, Ctrl-Z) and has not been reading what the engine sent: that stretch proves nothing and is left out of the count. The
# silence there was before it still counts.
WATCH_STALL_S = 1.0
NOT_RESPONDING = "The audio engine is not responding"
NO_CARD = "The sound card is not open"  # why a start is refused, should the engine have given no reason of its own

Registered = dict[Cell, tuple[list[Path | None], int | None]]  # per cell, the files of its stems and its length in bars (None: no grid)


class EngineUnavailable(Exception):
    """The engine cannot take a command right now; the message is the reason shown to the user."""


def _unit(value: float) -> float:
    """A fader or crossfader position as the mixer holds it: from 0 to 1."""
    return min(1.0, max(0.0, float(value)))


def _default_mix() -> dict:
    """The mix settings a new engine process starts with."""
    new = EngineState()
    decks = [{"volume": deck.volume, "muted": deck.muted, "soloed": deck.soloed, "stems_muted": list(deck.stems_muted)} for deck in new.decks]
    return {"quantize": new.quantize, "crossfader": new.crossfader, "decks": decks}


def _mix_commands(settings: dict) -> list[dict]:
    """The commands that set the mix to `settings` (the shape `Engine.settings` returns).

    A key that is missing is a setting left alone, and so is a deck or a list of stems that is not the shape it should be: what is
    stored may be older than this code. A value the engine cannot use is sent all the same, and dropped there with a reason.
    """
    commands: list[dict] = []
    if "quantize" in settings:
        commands.append({"op": "quantize", "beats": settings["quantize"]})
    if "crossfader" in settings:
        commands.append({"op": "crossfader", "value": settings["crossfader"]})
    decks = settings.get("decks")
    for deck, values in enumerate(decks[:DECKS] if isinstance(decks, list) else []):
        if not isinstance(values, dict):
            continue
        if "volume" in values:
            commands.append({"op": "deck_volume", "deck": deck, "value": values["volume"]})
        if "muted" in values:
            commands.append({"op": "deck_mute", "deck": deck, "on": values["muted"]})
        if "soloed" in values:
            commands.append({"op": "deck_solo", "deck": deck, "on": values["soloed"]})
        stems = values.get("stems_muted")
        commands.extend({"op": "stem_mute", "deck": deck, "stem": stem, "on": on} for stem, on in enumerate(stems[: len(STEMS)] if isinstance(stems, list) else []))
    return commands


def _tempo_command(tempo: float, cells: Registered) -> dict:
    return {"op": "tempo", "tempo": tempo, "cells": [{"deck": deck, "scene": scene, "paths": _wire(paths), "bars": bars} for (deck, scene), (paths, bars) in cells.items()]}


def _wire(paths: list[Path | None] | None) -> list[str | None] | None:
    """A cell's files as they cross to the engine: plain strings."""
    return None if paths is None else [None if path is None else str(path) for path in paths]


def _kept(paths: list[str | None]) -> list[Path | None]:
    """A cell's files as `registered` keeps them: as many entries as were given."""
    return [None if path is None else Path(path) for path in paths]


def _bad_tempo(bpm: object) -> str | None:
    """Why `bpm` is not a tempo the engine can play, or None if it is."""
    found = problem({"op": "tempo", "tempo": bpm, "cells": []})
    return None if found is None else found.removeprefix("tempo: ")


def _state(raw: dict, tempo_target: float) -> EngineState:
    """The state the engine reported, with the tempo target, which only the client knows."""
    known = {field.name for field in fields(EngineState)}
    values = {key: value for key, value in raw.items() if key in known}
    values["decks"] = [DeckState(**deck) for deck in raw["decks"]]
    return EngineState(**{**values, "tempo_target": tempo_target})


def _stopped(state: EngineState, reason: str) -> EngineState:
    """`state` with no engine behind it: not connected, nothing playing, the mix settings as they were."""
    decks = [replace(deck, meter=0.0, playing_scenes=[], fired_scenes=[]) for deck in state.decks]
    return replace(state, connected=False, reason=reason, is_playing=False, song_time=0.0, recording=False, decks=decks)


def _settled(state: EngineState) -> EngineState:
    """`state` without what moves all the time: the clock and the meters."""
    return replace(state, song_time=0.0, decks=[replace(deck, meter=0.0) for deck in state.decks])


class _Link:
    """One engine process, the pipe to it and the two threads on that pipe.

    Nothing but the writer thread writes to the pipe: a command goes on `outbox` and the writer sends it, so a process that has
    stopped reading can hold up that one thread and nobody who sends a command.
    """

    def __init__(self, device: str | None, on_state: Callable[[_Link, dict], None], on_lost: Callable[[_Link], None]):
        ctx = multiprocessing.get_context("spawn")
        self.conn, theirs = ctx.Pipe(duplex=True)
        self.proc = ctx.Process(target=run, args=(theirs, device), name="fableton-engine", daemon=True)
        try:
            self.proc.start()
        except BaseException:
            self.conn.close()
            raise
        finally:
            theirs.close()  # the process has its own copy; ours held open would hide its death from the reader
        self.pid = self.proc.pid
        self.up = True  # False once the process has died or hung up: nothing more is sent to it
        self.heard = False  # whether a state has come from it
        self.heard_at = time.monotonic()  # when the last one came; until the first, when the process was started
        self.opening = False  # whether that last one said the process was about to open a sound card
        self.settled = False  # whether it has got through a try at its sound card: it said it was about to open one and has reported since. With no card to try, whether it has reported at all
        self.silent = False  # whether it has gone `SILENT_S` without one: nothing is sent to it until it reports again
        self._cardless = device == NULL_DEVICE
        self.outbox: queue.SimpleQueue[dict | None] = queue.SimpleQueue()
        self._threads = [
            threading.Thread(target=self._read, args=(on_state, on_lost), name="fableton-engine-reader", daemon=True),
            threading.Thread(target=self._write, name="fableton-engine-writer", daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    def _read(self, on_state: Callable[[_Link, dict], None], on_lost: Callable[[_Link], None]) -> None:
        while True:
            try:
                message = self.conn.recv()
            except Exception:  # noqa: BLE001 - the pipe closed because the process ended, or what came down it was not a message
                break
            if isinstance(message, dict) and message.get("type") == "state":
                opening = bool(message.get("opening"))
                if self._cardless or (self.opening and not opening):  # nothing is sent from inside a try: the first state after the mark means the try is over
                    self.settled = True
                self.heard, self.heard_at, self.opening = True, time.monotonic(), opening
                try:
                    on_state(self, message["state"])
                except Exception:  # noqa: BLE001 - a listener that raises must not leave the engine unheard from then on
                    log.exception("A listener to the audio engine's state failed")
        on_lost(self)

    def _write(self) -> None:
        while (cmd := self.outbox.get()) is not None:
            try:
                self.conn.send(cmd)
            except OSError:  # the process has gone: the reader sees that too
                break
            except Exception:  # noqa: BLE001 - a command that cannot be pickled is that command's problem alone
                log.exception("Could not send %r to the audio engine", cmd.get("op"))

    def bury(self, kill: bool = False) -> int | None:
        """Tell the process to quit, wait for it to end, ending it if it will not, and tidy up after it. Returns its exit code.

        `kill` is for a process that is known not to be listening: it is killed at once, since asking would only be waited out.
        """
        self.up = False
        if kill:
            self.proc.kill()
        else:
            self.outbox.put({"op": "quit"})  # for a process that is still there; one that has died never reads it
        self.proc.join(QUIT_S)
        if self.proc.is_alive():
            self.proc.terminate()  # it finishes a recording and closes its stream on this signal too, so it gets as long again
            self.proc.join(QUIT_S)
        if self.proc.is_alive():
            self.proc.kill()
            self.proc.join()
        code = self.proc.exitcode
        self.outbox.put(None)
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join(1.0)
        self.conn.close()
        self.proc.close()
        return code


class Engine:
    """The audio engine as the backend sees it.

    It runs the engine in a process of its own, or with `inprocess=True` in this one, where nothing renders until `pump` is called:
    no thread and no sound card, for tests. Either way the methods are safe to call from any thread.

    The process is watched. When it dies, `send` raises `EngineUnavailable` at once until a new one is up, which takes a fraction of
    a second; the new one is told the tempo, every registered cell and the mix settings, and plays nothing until it is asked to.
    A process that is alive but has reported nothing for `SILENT_S` seconds is treated as not responding: the state says so and
    `send` raises until it reports again. After `HUNG_S` seconds of silence it is killed and replaced like a dead one. A process
    that last said it was opening a sound card, or has not said anything yet, is given `OPENING_S` seconds before either count
    begins; meanwhile the state shows the reason the engine itself gave.

    Nothing can be started without a sound card to play it through. While the state says `connected` False for an engine that was
    asked for a card (it is starting, opening the card, or the card is missing), `send` raises `EngineUnavailable` with the state's
    reason for `fire`, `fire_scene` and `start`, and takes every other command. An engine on the null device, or in this process,
    has no card to wait for.

    `on_change` and `on_meters` are called with the engine's lock held, on whichever thread brought the news, in the order the
    states arrived. They must be quick, and must not call `close`.

    Attributes:
        registered: Per cell, the files and bars last given to `register` or `retempo` (or sent as a `cell` or `tempo` command), with
            the paths as given, not padded to four: what a new process is told. A new dict replaces it at every change.
        exitcode: How the last engine process ended (0 after a quit, negative after a signal); None while one runs.
    """

    def __init__(
        self,
        device: str | None = None,
        on_change: Callable[[EngineState], None] | None = None,
        on_meters: Callable[[dict], None] | None = None,
        inprocess: bool = False,
    ):
        """Make the engine's handle. No process runs until `start`.

        Args:
            device: A sound card's name or index, None for the default output, or `"null"` for none: audio is rendered and thrown away.
            on_change: Called with the new state when anything but `song_time` and the meters has changed.
            on_meters: Called with `meters_frame(state)` for every state the engine reports, about 20 times a second.
            inprocess: Run the engine in this process, with no sound card and no thread.
        """
        self.registered: Registered = {}
        self.exitcode: int | None = None
        self._device = device
        self._on_change = on_change
        self._on_meters = on_meters
        self._lock = threading.RLock()  # guards everything below, the in-process core, and the order states are announced in
        self._life = threading.Lock()  # held by `start` and `close` from beginning to end, so that neither overtakes the other
        self._core = Core() if inprocess else None
        self._link: _Link | None = None
        self._watcher: threading.Thread | None = None
        self._halt = threading.Event()  # set by `close`: the watcher stops
        self._closed = False
        self._down = "The audio engine has not been started"  # why there is no process to send to
        self._state = EngineState()
        self._tempo_target = self._state.tempo
        self._tempo = self._state.tempo  # the tempo last sent to the engine: what it plays once it has switched
        self._mix = _default_mix()  # the mix settings last sent to the engine: what a new process is given
        if self._core is not None:
            self._state = _state({**self._core.snapshot(), "connected": True, "device": NULL_DEVICE}, self._tempo_target)

    # -- life ------------------------------------------------------------------

    def start(self) -> None:
        """Start the engine process and the thread that watches it. Returns once the process is started, before it is up: commands
        sent in the meantime wait for it, but for the ones `send` refuses until a sound card is open. Does nothing the second
        time, or for an in-process engine.

        Raises:
            EngineUnavailable: the engine has been closed.
        """
        with self._life:
            if self._closed:
                raise EngineUnavailable("The audio engine is closed")
            if self._core is not None or self._watcher is not None:
                return
            try:
                self._launch()
            except Exception as err:  # noqa: BLE001 - the watcher keeps trying
                self._failed(err)
            self._watcher = threading.Thread(target=self._watch, name="fableton-engine-watch", daemon=True)
            self._watcher.start()

    def close(self) -> None:
        """Stop the engine for good: the process is told to quit and waited for. `send` raises `EngineUnavailable` from here on."""
        with self._life:
            with self._lock:
                if self._closed:
                    return
                self._closed = True
                self._state = _stopped(self._state, "The audio engine is closed")
                if self._core is not None:
                    self._core.close()
            self._halt.set()
            if self._watcher is not None:
                self._watcher.join()
            link = self._link  # the watcher has stopped, so this is the last one
            if link is not None:
                code = link.bury()
                with self._lock:
                    self._link, self.exitcode = None, code

    def listen(self, on_change: Callable[[EngineState], None] | None = None, on_meters: Callable[[dict], None] | None = None) -> None:
        """Report to these listeners from now on, in place of the ones the engine was made with or given before.

        It is for whoever is handed an engine that was made before there was anyone to listen to it. Nothing is announced by
        this call itself. What holds for the constructor's listeners holds for these: they are called with the engine's lock
        held, must be quick, and must not call `close`.

        Args:
            on_change: Called with the new state when anything but `song_time` and the meters has changed. None: nobody is told.
            on_meters: Called with `meters_frame(state)` for every state the engine reports. None: nobody is told.
        """
        with self._lock:
            self._on_change, self._on_meters = on_change, on_meters

    @property
    def pid(self) -> int | None:
        """The id of the engine process, or None while there is none to send to."""
        link = self._link
        return link.pid if link is not None and link.up else None

    @property
    def connected(self) -> bool:
        """Whether the engine process is up and its sound card is open."""
        return self._state.connected

    # -- commands --------------------------------------------------------------

    def send(self, op: str, **params: object) -> None:
        """Send one command; the table is in `fableton.engine.process`. A command the engine cannot carry out is dropped there, and
        `latest().reason` says why. `"quit"` closes the engine.

        Raises:
            EngineUnavailable: the engine process is down, not responding, not started, or closed; or the command is `fire`,
                `fire_scene` or `start` and the engine's sound card is not open, in which case the message is the reason the
                engine gives ("Opening ...", "Can't open ..."). It is raised at once: `send` never waits for the process.
        """
        if op == "quit":
            self.close()
            return
        self._send({"op": op, **params})

    def register(self, deck: int, scene: int, paths: list[Path | None] | None, bars: int | None) -> None:
        """Give a cell its loop files, one for each stem, and their length in bars (None for a loop with no grid); `paths=None` forgets the cell.

        A cell that is playing swaps to the new files on the next bar line; one that is fired and waiting for audio starts on them.

        Raises:
            EngineUnavailable: as for `send`. Nothing is registered.
        """
        self._send({"op": "cell", "deck": deck, "scene": scene, "paths": _wire(paths), "bars": bars})

    def retempo(self, tempo: float, cells: Registered) -> None:
        """Change the engine's tempo, with the loops cut for it, and make `registered` exactly `cells`.

        The engine switches on the next bar line, or at once if the transport is stopped. A cell in use that is not in `cells` goes
        silent at the switch and stays fired: it comes back, in phase, when `register` gives it loops for the new tempo.

        Raises:
            EngineUnavailable: as for `send`. Nothing is changed.
        """
        self._send(_tempo_command(tempo, cells))

    def set_tempo_target(self, bpm: float) -> None:
        """Note the tempo that has been asked for. It changes `latest().tempo_target`, `bar` and `settings()["tempo"]`; the engine
        itself changes tempo when `retempo` gives it the loops.

        Raises:
            ValueError: `bpm` is not a tempo the engine can play, 20 to 999.
        """
        if (found := _bad_tempo(bpm)) is not None:
            raise ValueError(found)
        with self._lock:
            self._tempo_target = float(bpm)
            self._announce(replace(self._state, tempo_target=self._tempo_target), meters=False)

    @property
    def bar(self) -> int:
        """Samples in a bar at the tempo target: the length loops are to be cut for."""
        return bar_samples(self._tempo_target)

    def latest(self) -> EngineState:
        """The engine's state as last reported: about 50 ms old with a process, and fresh after every `send` and `pump` in-process."""
        return self._state

    def settings(self) -> dict:
        """The mix as it has been set, to be stored and given back to `apply_settings`:
        `{"tempo", "quantize", "crossfader", "decks": [{"volume", "muted", "soloed", "stems_muted"}] * 8}`, with `tempo` the target.

        It is what was sent, not what has been reported back, so a setting made a moment before the process died is in it.
        """
        with self._lock:
            decks = [{**deck, "stems_muted": list(deck["stems_muted"])} for deck in self._mix["decks"]]
            return {"tempo": self._tempo_target, "quantize": self._mix["quantize"], "crossfader": self._mix["crossfader"], "decks": decks}

    def apply_settings(self, settings: dict) -> None:
        """Set the mix to what `settings()` returned earlier. The tempo becomes the target and the engine's own tempo.

        In-process, a block is then rendered, so that every gain has reached its setting before anything can be fired. (A process
        renders all the time.)

        Raises:
            EngineUnavailable: as for `send`.
        """
        with self._lock:
            tempo = settings.get("tempo")
            if tempo is not None and _bad_tempo(tempo) is None:  # a stored tempo that cannot be played is left out, like any other value the engine would drop
                self.set_tempo_target(tempo)
                if float(tempo) != self._tempo:
                    self.retempo(tempo, self.registered)
            for cmd in _mix_commands(settings):
                self._send(cmd)
            if self._core is not None:
                self.pump(BLOCK)

    def pump(self, frames: int) -> None:
        """Render `frames` samples and refresh the state. Only for an in-process engine, where nothing else renders.

        Raises:
            RuntimeError: this engine runs a process.
            EngineUnavailable: the engine has been closed.
        """
        if self._core is None:
            raise RuntimeError("pump is for an in-process engine; a process renders by itself")
        with self._lock:
            if self._closed:
                raise EngineUnavailable("The audio engine is closed")
            self._core.render(frames)
            self._refresh()

    # -- internals -------------------------------------------------------------

    def _send(self, cmd: dict) -> None:
        with self._lock:
            self._deliver(cmd)
            if problem(cmd) is None:
                self._note(cmd)

    def _deliver(self, cmd: dict) -> None:
        """Hand a command to the engine, or raise `EngineUnavailable`. Called with the lock held."""
        if self._closed:
            raise EngineUnavailable("The audio engine is closed")
        if self._core is not None:
            self._core.handle(cmd)
            self._core.render(0)  # no audio, but the change is made, so the state that follows shows it
            self._refresh()
            return
        link = self._link
        if link is None or not link.up or link.silent:
            raise EngineUnavailable(self._down)
        if cmd["op"] in STARTS and self._device != NULL_DEVICE and not self._state.connected:
            # The engine would drop it for the same reason, and all the caller could do is read that in the state later. This
            # goes by the last state heard; the engine checks again for itself, against the card as it is.
            raise EngineUnavailable(self._state.reason or NO_CARD)
        link.outbox.put(cmd)

    def _note(self, cmd: dict) -> None:
        """Keep what a command that was sent told the engine and a new process would have to be told again: a cell's files, the
        tempo, a mix setting as the mixer will hold it."""
        op = cmd["op"]
        if op == "cell":
            registered = dict(self.registered)  # replaced, not changed, so that a reader on another thread never sees it half done
            if cmd["paths"] is None:
                registered.pop((cmd["deck"], cmd["scene"]), None)
            else:
                registered[(cmd["deck"], cmd["scene"])] = (_kept(cmd["paths"]), cmd["bars"])
            self.registered = registered
        elif op == "tempo":
            self._tempo = float(cmd["tempo"])
            self.registered = {(cell["deck"], cell["scene"]): (_kept(cell["paths"]), cell["bars"]) for cell in cmd["cells"]}
        elif op == "quantize":
            self._mix["quantize"] = cmd["beats"]
        elif op == "crossfader":
            self._mix["crossfader"] = _unit(cmd["value"])
        elif op == "deck_volume":
            self._mix["decks"][cmd["deck"]]["volume"] = _unit(cmd["value"])
        elif op == "deck_mute":
            self._mix["decks"][cmd["deck"]]["muted"] = cmd["on"]
        elif op == "deck_solo":
            self._mix["decks"][cmd["deck"]]["soloed"] = cmd["on"]
        elif op == "stem_mute":
            self._mix["decks"][cmd["deck"]]["stems_muted"][cmd["stem"]] = cmd["on"]

    def _refresh(self) -> None:
        """Take the in-process core's state. Called with the lock held."""
        self._announce(_state({**self._core.snapshot(), "connected": True, "device": NULL_DEVICE}, self._tempo_target))

    def _announce(self, state: EngineState, meters: bool = True) -> None:
        """Make `state` the latest and tell the listeners. Called with the lock held, so states go out in the order they came."""
        before, self._state = self._state, state
        if self._on_change is not None and _settled(state) != _settled(before):
            self._on_change(state)
        if meters and self._on_meters is not None:
            self._on_meters(meters_frame(state))

    def _launch(self) -> None:
        """Start an engine process and tell it what the last one knew. Only ever called by one thread at a time: `start`, then the watcher."""
        link = _Link(self._device, self._reported, self._lost)
        with self._lock:
            if not self._closed:
                link.outbox.put(_tempo_command(self._tempo, self.registered))  # ahead of anything `send` adds: a new process knows nothing
                for cmd in _mix_commands(self._mix):
                    link.outbox.put(cmd)
                self._link, self.exitcode = link, None
                return
        link.bury()  # closed while it was starting

    def _reported(self, link: _Link, raw: dict) -> None:
        """A state has come from the process. Runs on the link's reader thread."""
        with self._lock:
            if link is self._link and link.up and not self._closed:
                link.silent = False  # whatever it was taken for, it is responding now
                self._announce(_state(raw, self._tempo_target))

    def _lost(self, link: _Link) -> None:
        """The process has died or hung up: `send` raises from here on. Called by the reader when the pipe closes and by the watcher
        when the process is dead, whichever notices first."""
        with self._lock:
            if not link.up:
                return
            link.up = False
            if link is self._link and not self._closed:
                self._went_down("The audio engine stopped; restarting it")

    def _failed(self, err: Exception) -> None:
        """A process could not be started."""
        with self._lock:
            self._went_down(f"Can't start the audio engine: {err}")

    def _went_down(self, reason: str, state: EngineState | None = None) -> None:
        """Note why nothing can be sent to the engine, and tell the listeners: `state`, or without one the last state with nothing
        playing. Called with the lock held, on the engine's own threads, which a listener that raises must not stop."""
        self._down = reason
        try:
            self._announce(_stopped(self._state, reason) if state is None else state, meters=False)
        except Exception:  # noqa: BLE001
            log.exception("A listener to the audio engine's state failed")

    def _judge(self, link: _Link | None, now: float, gap: float) -> str:
        """What the watcher makes of the engine process at `now`, `gap` seconds after it last looked.

        Returns:
            "none": there is no process. "down": it has died, or hung up. "hung": it is alive and has been silent for `HUNG_S`,
            to be killed. "up": anything else; a process silent for `SILENT_S` is marked as not responding on the way.

        Some silences are not held against the process. One that follows its saying it was about to open a sound card is put down
        to the open, and one before it has said anything to its still starting, each for up to `OPENING_S`. And a stretch in which
        the watcher itself did not run (`gap` over `WATCH_STALL_S`: this process was stopped) proves nothing, since nothing the
        engine sent was being read: the count is paused for it, by moving the time last heard on by its length, and nothing is
        judged on this look, which gives the reader a moment to take in what was waiting. The silence counted before it is kept.
        """
        if link is None:
            return "none"
        if gap > WATCH_STALL_S:
            link.heard_at = min(now, link.heard_at + gap)  # never past now: if it was heard from inside the stretch, there is no silence left to count
            return "up"
        if not (link.up and link.proc.is_alive()):
            return "down"

        def quiet() -> float:
            return now - link.heard_at - (OPENING_S if link.opening or not link.heard else 0.0)

        if quiet() >= HUNG_S:
            return "hung"
        if quiet() >= SILENT_S:
            with self._lock:  # looked at again with the lock held: a state may have come in the meantime
                if link is self._link and link.up and not link.silent and not self._closed and quiet() >= SILENT_S:
                    # `send` raises until it reports again. The rest of the state stays as last reported: nobody knows what it is doing.
                    link.silent = True
                    self._went_down(NOT_RESPONDING, replace(self._state, connected=False, reason=NOT_RESPONDING))
        return "up"

    def _watch(self) -> None:
        """Bring the engine process back whenever it is gone, or has been silent for too long. Runs on its own thread until `close`."""
        delay = RESTART_S
        looked = time.monotonic()
        while not self._halt.wait(WATCH_S):
            link, now = self._link, time.monotonic()
            verdict = self._judge(link, now, now - looked)
            if verdict == "up":
                looked = time.monotonic()
                continue
            if link is not None:
                self._lost(link)
                try:
                    code = link.bury(kill=verdict == "hung")  # it would not hear a quit
                except Exception:  # noqa: BLE001 - whatever went wrong tidying up, the engine still has to come back
                    log.exception("Could not tidy up after the audio engine process")
                    code = None
                if verdict == "hung":
                    log.warning("The audio engine process did not respond for %.1f s and was killed (exit code %s); starting another", now - link.heard_at, code)
                else:
                    log.warning("The audio engine process ended (exit code %s); starting another", code)
                with self._lock:
                    self._link, self.exitcode = None, code
                # A process that ends before it has got through a try at its card would most likely do so again, the card being
                # the same: each such end doubles the wait. Its having said it was up is not enough, since it says so before the try.
                delay = RESTART_S if link.settled else min(RESTART_MAX_S, delay * 2)
            if not self._halt.wait(delay):
                try:
                    self._launch()
                except Exception as err:  # noqa: BLE001 - whatever stops a process starting, say so and try again
                    self._failed(err)
                    delay = min(RESTART_MAX_S, delay * 2)
            looked = time.monotonic()  # tidying up and starting a process take a while: that is not the watcher having been stopped
