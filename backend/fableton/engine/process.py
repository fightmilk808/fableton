"""The engine process: the mixer with a sound card to play through, its loop files read for it and its output recorded.

`Core` is all of that but the sound card, so it can be tested, and can run inside the backend (`Engine(inprocess=True)`). `Output` is
whatever asks `Core` for audio: the sound card's stream, or a timer while there is none. `run` is the process itself: it takes commands
off a pipe, hands them to `Core`, and sends the state back about 20 times a second as `{"type": "state", "state": {...}}`.

A command is a dict with an `op` key. This table is the contract between the client and the process:

| `op` | Other keys | Effect |
|---|---|---|
| `cell` | `deck`, `scene`, `paths` (up to four files, `None` for a stem the cell does not have; or `None` for the whole value), `bars` (`int`, or `None` for a loop with no grid) | Register, replace or (with `paths: None`) forget a cell's files. A cell that is in use is read and loaded at once: playing, it swaps on the bar line |
| `fire` | `deck`, `scene` | Fire the cell, reading its files if they are not in memory. Nothing happens for a cell with no files registered, and one none of whose files can be read is not launched |
| `stop_cell` | `deck`, `scene` | Stop the deck if that scene is the one playing or fired |
| `fire_scene` | `scene` | Fire every registered cell in the scene, all on one boundary |
| `stop_all`, `start`, `stop_transport` | none | As named |
| `stem_mute` | `deck`, `stem`, `on` | |
| `deck_volume` | `deck`, `value` | |
| `deck_mute`, `deck_solo` | `deck`, `on` | |
| `crossfader` | `value` | |
| `quantize` | `beats` | One of `QUANTIZE_BEATS` |
| `tempo` | `tempo`, `cells` (a list of `{deck, scene, paths, bars}`) | Read the given cells that are in use, change the tempo with them on the next bar line, and forget the files of every cell not in the list |
| `record_start` | `path` | Start writing the master output to a 24-bit FLAC at `path` |
| `record_stop` | none | Close the file; `last_recording` becomes its path |
| `quit` | none | Stop the stream and exit |

A command that cannot be carried out is dropped, and `reason` in the state says why. While a sound card is asked for and none is
open, the transport is stopped and `fire`, `fire_scene` and `start` are dropped with the reason the card is missing; every other
command is still taken. That goes for a start that is already waiting in the pipe when a try at the card ends, also when that try
opened the card: what is in the pipe then is carried out before the card is let into use. It does not go for a start that is still
in the client's outbox at that moment, not yet written to the pipe: that one is read afterwards and carried out. The client refuses
a start itself while the last state it heard does not say `connected`, so that the caller is told (`client.Engine.send`).
"""

from __future__ import annotations

import collections
import contextlib
import copy
import math
import os
import queue
import signal
import sys
import threading
import time
import weakref
from collections.abc import Callable
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
import soundfile as sf

from fableton.engine.mixer import BLOCK, SR, Cell, Loop, Mixer, bar_samples
from fableton.engine.state import DECKS, QUANTIZE_BEATS, SCENES, STEMS

NULL_DEVICE = "null"  # the device name that means no sound card: audio is rendered on a timer and goes nowhere
SNAPSHOT_FRAMES = 4 * BLOCK  # in the process the audio side takes a snapshot of the mixer every fourth block: 21.5 times a second
PUBLISH_S = 0.05  # the state goes up the pipe for each snapshot, and at least this often when none is being taken
# While it reads loop files the process cannot do that: the reading and the sending are the same thread. So between the files of a
# load it sends the state whenever this long has passed since the last one. The client takes 3 s without a state for a process that
# is not responding and 10 s for one to kill (`client.SILENT_S`, `client.HUNG_S`). With this well under the first, those two only
# trip when one read, or one call, makes no progress for that long, however long the whole load takes.
ALIVE_S = 0.5
POLL_S = 0.005  # how long the process waits for a command before it looks at the sound card and the state again
RETRY_S = 2.0  # between tries at opening a sound card that is not there
STALL_S = 1.0  # a stream that has not asked for audio for this long has lost its sound card
RECORD_CLOSE_S = 2.0  # how long closing a recording waits for the disk; the client gives a process told to quit longer than this before it ends it
STARTS = ("fire", "fire_scene", "start")  # the commands that can start the transport: dropped while there is no sound card to play through
# Python hands the interpreter from one thread to another every 5 ms unless told otherwise, and a block lasts 11.6 ms. The sound card's
# thread has to take it from the thread that is reading a loop file, so the engine process switches every millisecond instead.
SWITCH_S = 0.001

Files = tuple[tuple[str | None, ...], int | None]  # a cell's files, one entry for each stem, and its length in bars


def _one_line(err: Exception) -> str:
    return " ".join(str(err).split()) or type(err).__name__


# -- checking a command --------------------------------------------------------


def _index(cmd: dict, key: str, count: int) -> str | None:
    """A plain int below `count`: not True, and not a negative number, which the mixer would count from the end."""
    value = cmd.get(key)
    return None if type(value) is int and 0 <= value < count else f"{key} is 0 to {count - 1}, got {value!r}"


def _deck(cmd: dict) -> str | None:
    return _index(cmd, "deck", DECKS)


def _scene(cmd: dict) -> str | None:
    return _index(cmd, "scene", SCENES)


def _stem(cmd: dict) -> str | None:
    return _index(cmd, "stem", len(STEMS))


def _real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _on(cmd: dict) -> str | None:
    return None if isinstance(cmd.get("on"), bool) else f"on is True or False, got {cmd.get('on')!r}"


def _value(cmd: dict) -> str | None:
    return None if _real(cmd.get("value")) else f"value is a number, got {cmd.get('value')!r}"


def _beats(cmd: dict) -> str | None:
    beats = cmd.get("beats")
    return None if type(beats) is int and beats in QUANTIZE_BEATS else f"beats is one of {QUANTIZE_BEATS}, got {beats!r}"


def _tempo(cmd: dict) -> str | None:
    tempo = cmd.get("tempo")
    return None if _real(tempo) and 20 <= tempo <= 999 else f"tempo is 20 to 999 BPM, got {tempo!r}"


def _files(cmd: dict) -> str | None:
    paths, bars = cmd.get("paths"), cmd.get("bars", "nothing")
    if not isinstance(paths, (list, tuple)) or len(paths) > len(STEMS) or not all(path is None or isinstance(path, (str, os.PathLike)) for path in paths):
        return f"paths is up to {len(STEMS)} file paths, with None for a stem the cell does not have, got {paths!r}"
    if bars is not None and (type(bars) is not int or bars < 1):
        return f"bars is a whole number of bars, or None for a loop with no grid, got {bars!r}"
    return None


def _cell_files(cmd: dict) -> str | None:
    if "paths" in cmd and cmd["paths"] is None:  # forget the cell
        return None
    return _files(cmd)


def _cells(cmd: dict) -> str | None:
    cells = cmd.get("cells")
    if not isinstance(cells, (list, tuple)):
        return f"cells is a list of cells, got {cells!r}"
    for cell in cells:
        if not isinstance(cell, dict):
            return f"a cell is a dict of deck, scene, paths and bars, got {cell!r}"
        if (found := _deck(cell) or _scene(cell) or _files(cell)) is not None:
            return found
    return None


def _path(cmd: dict) -> str | None:
    path = cmd.get("path")
    return None if isinstance(path, (str, os.PathLike)) and os.fspath(path) else f"path is a file path, got {path!r}"


_CHECKS: dict[str, tuple[Callable[[dict], str | None], ...]] = {
    "cell": (_deck, _scene, _cell_files),
    "fire": (_deck, _scene),
    "stop_cell": (_deck, _scene),
    "fire_scene": (_scene,),
    "stop_all": (),
    "start": (),
    "stop_transport": (),
    "stem_mute": (_deck, _stem, _on),
    "deck_volume": (_deck, _value),
    "deck_mute": (_deck, _on),
    "deck_solo": (_deck, _on),
    "crossfader": (_value,),
    "quantize": (_beats,),
    "tempo": (_tempo, _cells),
    "record_start": (_path,),
    "record_stop": (),
    "quit": (),
}


def problem(cmd: object) -> str | None:
    """Why a command cannot be carried out, or None if every value in it is one the engine can use.

    `Core.handle` drops a command that has a problem, and the client uses the same check to know which of the commands it sends
    take effect. Keys a command does not use are ignored.
    """
    if not isinstance(cmd, dict) or not isinstance(cmd.get("op"), str):
        return f"a command is a dict with an op, got {cmd!r}"
    checks = _CHECKS.get(cmd["op"])
    if checks is None:
        return f"unknown command {cmd['op']!r}"
    try:
        for check in checks:
            if (found := check(cmd)) is not None:
                return f"{cmd['op']}: {found}"
    except Exception as err:  # noqa: BLE001 - a value so odd that looking at it raises is a problem too
        return f"{cmd['op']}: {_one_line(err)}"
    return None


def _entry(cmd: dict) -> Files:
    """A cell's files as the core keeps them: four entries, padded with None, and the bars."""
    paths = tuple(None if path is None else os.fspath(path) for path in cmd["paths"])
    return paths + (None,) * (len(STEMS) - len(paths)), cmd["bars"]


# -- loop files and recordings -------------------------------------------------


def _samples(path: Path) -> np.ndarray:
    """The samples of a loop file as float32 `(n, 2)`; a mono file becomes two equal channels.

    Raises:
        ValueError: the file is missing, unreadable, empty, not 44.1 kHz, or has more than two channels. The message names it.
    """
    if not path.exists():
        raise ValueError(f"File not found: {path.name}")
    try:
        audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception as err:  # noqa: BLE001 - whatever is wrong with the file, it is a stem the cell does not have
        raise ValueError(f"Could not read {path.name}: {_one_line(err)}") from err
    if rate != SR:
        raise ValueError(f"{path.name} is {rate} Hz, not {SR} Hz")
    if len(audio) == 0:
        raise ValueError(f"{path.name} is empty")
    if audio.shape[1] == 1:
        return np.repeat(audio, 2, axis=1)
    if audio.shape[1] != 2:
        raise ValueError(f"{path.name} has {audio.shape[1]} channels, not 1 or 2")
    return audio


class _Held:
    """One reading of a cell's files, kept so that its samples are only ever freed on the control side.

    The mixer is given the `Loop` objects and drops them when it likes, on the audio side: at a swap, a tempo switch, the end of a
    fade. Freeing a loop's samples there would cost the audio thread milliseconds, so `arrays` holds the samples whatever the mixer
    does, and `refs` tells the control side when the mixer has let the last loop go: only then does it drop `arrays`.
    """

    __slots__ = ("cell", "files", "loops", "arrays", "refs", "seq", "asked")

    def __init__(self, cell: Cell, files: Files, loops: list[Loop | None]):
        self.cell = cell
        self.files = files  # what it was read from
        self.loops: list[Loop | None] | None = loops  # None once the core has no more use for it and only waits for the mixer
        self.arrays = [loop.audio for loop in loops if loop is not None]
        self.refs = [weakref.ref(loop) for loop in loops if loop is not None]
        self.seq = 0  # the number of the change that handed it to the mixer
        self.asked = False  # whether the mixer has been told to unload the cell since the core had no more use for this

    def alive(self) -> bool:
        """Whether a loop of it still exists: the mixer holds it, or a change that carries it has not been made yet."""
        return any(ref() is not None for ref in self.refs)


class _Tape:
    """A recording under way: the blocks `render` has queued, and the thread that writes them to the file."""

    def __init__(self, path: Path):
        """Open `path` as a 24-bit FLAC and start the writer. Raises whatever soundfile raises if it cannot be opened."""
        self.path = path
        self.error: str | None = None  # set by the writer if the file cannot be written; `render` then stops queuing
        self.blocks: queue.SimpleQueue[np.ndarray | None] = queue.SimpleQueue()
        self._file = sf.SoundFile(str(path), "w", samplerate=SR, channels=2, format="FLAC", subtype="PCM_24")
        self._thread = threading.Thread(target=self._write, name="fableton-engine-recorder", daemon=True)
        self._thread.start()

    def _write(self) -> None:
        try:
            while (block := self.blocks.get()) is not None:
                self._file.write(block)
        except Exception as err:  # noqa: BLE001 - a full disk ends the recording, not the engine
            self.error = _one_line(err)
        finally:
            with contextlib.suppress(Exception):
                self._file.close()

    def close(self) -> None:
        """Write what is queued and close the file. Called on the control side."""
        self.blocks.put(None)
        self._thread.join(RECORD_CLOSE_S)
        if self._thread.is_alive() and self.error is None:
            self.error = "the disk did not finish writing it"


# -- the engine without its sound card -----------------------------------------


class Core:
    """The engine without its sound card: commands in on one side, blocks of audio out on the other.

    Two sides use it, and every method belongs to one of them.

    - The control side calls `handle`, `snapshot`, `hold` and `close`, from one thread or under one lock. It checks commands, reads
      loop files, keeps the recording and decides what stays in memory. It never touches the mixer: what it wants done there it queues.
    - The audio side calls `render`, from one thread at a time. It alone touches the mixer: it makes the queued changes at the start
      of a block, mixes the block, and every so often leaves a snapshot of the mixer for the control side to read.

    Nothing blocks the audio side: changes cross on a deque, the snapshot is one tuple swapped in whole, and recorded blocks go on a
    queue that a writer thread empties.

    Attributes:
        snapshot_frames: Frames between the snapshots `render` takes. 0, the default, takes one at the end of every call, which is
            what a caller with no audio thread wants; the process sets `SNAPSHOT_FRAMES`.
        snapshots: How many snapshots `render` has taken.
        underruns: How many blocks the sound card asked for too late to play in time. Whoever drives `render` counts them, on the
            audio side; the snapshot reports the count.
        reading: If set, called on the control side after each loop file has been read. A load of many files can take seconds, and
            `handle` does not return until it is done; whoever runs the core can use this to show that it is still getting on.
            `peek` is safe to call from it; `snapshot` is not.
    """

    def __init__(self, tempo: float = 128.0, quantize: int = 4):
        self.snapshot_frames = 0
        self.snapshots = 0
        self.underruns = 0
        self.reading: Callable[[], None] | None = None
        self._mixer = mixer = Mixer(tempo, quantize)
        self._plain: dict[str, tuple[Callable, tuple[str, ...]]] = {  # the commands that are one call to the mixer with the command's own values
            "stop_all": (mixer.stop_all, ()),
            "start": (mixer.start, ()),
            "stop_transport": (mixer.stop_transport, ()),
            "stem_mute": (mixer.set_stem_mute, ("deck", "stem", "on")),
            "deck_volume": (mixer.set_deck_volume, ("deck", "value")),
            "deck_mute": (mixer.set_deck_mute, ("deck", "on")),
            "deck_solo": (mixer.set_deck_solo, ("deck", "on")),
            "crossfader": (mixer.set_crossfader, ("value",)),
            "quantize": (mixer.set_quantize, ("beats",)),
        }
        # Control side to audio side.
        self._changes: collections.deque[tuple[tuple[int, Callable, tuple], ...]] = collections.deque()  # pieces of work, in order; each is one or more changes (number, call, arguments) to make in the same block
        self._tape: _Tape | None = None  # the recording `render` queues its blocks on
        # Audio side to control side.
        self._report: tuple[dict, frozenset[Cell], int] = ({**mixer.snapshot(), "underruns": 0}, frozenset(), 0)  # the latest snapshot, the cells in use then, and the number of the last change made by then
        self._failures: collections.deque[tuple[int, str]] = collections.deque()  # changes the mixer refused: (number, why)
        # Audio side only.
        self._applied = 0  # the number of the last change made
        self._since = 0  # frames rendered since the last snapshot was due
        self._heard = 0  # frames rendered since the last snapshot was taken
        # Control side only.
        self._seq = 0  # the number of the last change queued
        self._piece: list[tuple[int, Callable, tuple]] | None = None  # changes being gathered to go to the audio side as one piece
        self._hold: str | None = None  # why the transport may not be started, while it may not
        self._gated = False  # whether `_reason` is that of a command dropped because of the hold
        self._halted = 0  # the number of the last transport stop queued: a report older than it may still say the transport is running
        self._registered: dict[Cell, Files] = {}
        self._loaded: dict[Cell, _Held] = {}  # what each cell has in memory, as far as the mixer has been told
        self._retired: list[_Held] = []  # audio the mixer has been told to drop but may still be playing
        self._touched: dict[Cell, int] = {}  # per cell, the number of the last change that fires or loads it
        self._reason: str | None = None
        self._shown = True  # whether `snapshot` has reported `_reason` yet
        self._last_recording: str | None = None

    @property
    def loaded(self) -> set[Cell]:
        """(control side) The cells whose audio is in memory."""
        return set(self._loaded)

    def handle(self, cmd: dict) -> None:
        """(control side) Carry out one command, or drop it and say why in `reason`. Never raises.

        Nothing here touches the mixer: what the command changes in the mix is queued, and `render` makes the change at the start of
        its next block. Loop files are read here, before their load is queued.
        """
        found = problem(cmd)
        if found is not None:
            self._say(found)
            return
        op = cmd["op"]
        if self._hold is not None and op in STARTS:
            self._say(self._hold)
            self._gated = True
            return
        if self._shown:
            self._reason, self._gated = None, False
        self._collect()
        try:
            if op in self._plain:
                call, keys = self._plain[op]
                seq = self._queue(call, *(cmd[key] for key in keys))
                if op == "stop_transport":
                    self._halted = seq
            else:
                getattr(self, f"_on_{op}")(cmd)
        except Exception as err:  # noqa: BLE001 - nothing a caller sends may raise
            self._say(f"{op}: {_one_line(err)}")

    def render(self, frames: int) -> np.ndarray:
        """(audio side) Make the queued changes, then mix the next `frames` samples. Never raises.

        Returns:
            float32 audio of shape `(frames, 2)`. It is the caller's to keep or change: a recording gets a copy of its own.
        """
        changes = self._changes
        while changes:
            for seq, call, args in changes.popleft():
                try:
                    call(*args)
                except Exception as err:  # noqa: BLE001 - a change the mixer refuses is dropped; the audio goes on
                    self._failures.append((seq, _one_line(err)))
                self._applied = seq
        out = None
        try:
            out = self._mixer.render(frames)
            tape = self._tape
            if tape is not None and tape.error is None and len(out):
                tape.blocks.put(out.copy())
            self._since += len(out)
            self._heard += len(out)
            if self._since >= self.snapshot_frames:
                self._since = 0
                self._take()
        except Exception as err:  # noqa: BLE001 - a reason, and silence if need be, rather than an exception in the sound card's thread
            self._failures.append((0, f"The mixer failed: {_one_line(err)}"))
            if out is None:
                out = np.zeros((max(frames, 0), 2), dtype=np.float32)
        return out

    def snapshot(self) -> dict:
        """(control side) The mixer's state as the audio side last left it, plus `recording`, `last_recording` and `reason`.

        Reading it changes nothing a second reader could miss: the meters are the peaks of the audio rendered up to that snapshot,
        however often it is read. It is also where the control side tidies up: it takes in what the mixer refused, ends a recording
        that could not be written, asks for cells that are in memory but no longer in use to be unloaded, and frees the samples of
        loops the mixer has let go.
        """
        snap, in_use, applied = self._report
        self._collect()
        if self._tape is not None and self._tape.error is not None:
            self._stop_recording()
        self._retired = [held for held in self._retired if held.alive()]  # the samples of the rest are freed here
        # A cell is out of use when the audio side says so in a report that takes in every change that could have put it in use. The
        # mixer is told to forget such a cell if the core counts it as in memory, or if a loop of it the core gave up on is still
        # held there (a reload the mixer refused leaves the audio from before in place).
        kept = [*self._loaded, *(held.cell for held in self._retired if not held.asked)]
        for cell in dict.fromkeys(kept):
            if cell not in in_use and self._touched.get(cell, 0) <= applied:
                self._unload(cell)
        self._shown = True
        return {**copy.deepcopy(snap), "recording": self._tape is not None, "last_recording": self._last_recording, "reason": self._reason}

    def peek(self) -> dict:
        """(control side) What `snapshot` returns, without any of its tidying up: nothing is unloaded or freed, and the reason is not
        counted as reported. It asks nothing of the audio side either, so it can be called in the middle of a command, between the
        files of a long load."""
        return {**copy.deepcopy(self._report[0]), "recording": self._tape is not None, "last_recording": self._last_recording, "reason": self._reason}

    def hold(self, reason: str | None) -> None:
        """(control side) Keep the transport stopped, with `reason` as why; None lets it be started again.

        While it is held, `fire`, `fire_scene` and `start` are dropped with `reason`, and every other command is taken as usual.
        Each call with a reason also stops the transport, which leaves the cells that were playing armed. When the hold is lifted,
        a reason left by a command it dropped is cleared with it, since it is no longer true; a reason from anything else stays.
        """
        self._hold = reason
        if reason is not None:
            self._halted = self._queue(self._mixer.stop_transport)
        elif self._gated:
            self._reason, self._shown, self._gated = None, True, False

    def close(self) -> None:
        """(control side) Finish a recording that is under way."""
        self._stop_recording()

    # -- audio side ------------------------------------------------------------

    def _take(self) -> None:
        """Leave a snapshot of the mixer for the control side. This is the one place the mixer's snapshot is taken, since taking it sets the meters back to zero."""
        snap = self._mixer.snapshot()
        snap["underruns"] = self.underruns
        if not self._heard:  # nothing was rendered since the last one, so its meters still stand
            for deck, last in zip(snap["decks"], self._report[0]["decks"]):
                deck["meter"] = last["meter"]
        self._heard = 0
        self._report = (snap, frozenset(self._mixer.in_use()), self._applied)
        self.snapshots += 1

    def _fire_all(self, cells: list[Cell]) -> None:
        for cell in cells:
            self._mixer.fire(cell)

    def _stop_cell(self, cell: Cell) -> None:
        if cell in self._mixer.in_use():
            self._mixer.stop(cell[0])

    # -- control side ----------------------------------------------------------

    def _queue(self, call: Callable, *args: object) -> int:
        """Hand a change to the audio side and return its number."""
        self._seq += 1
        change = (self._seq, call, args)
        if self._piece is not None:
            self._piece.append(change)
        else:
            self._changes.append((change,))
        return self._seq

    @contextlib.contextmanager
    def _together(self):
        """Hand every change queued inside to the audio side as one piece, which it makes at the start of one block: never some of
        them in one block and the rest in the next."""
        self._piece = piece = []
        try:
            yield
        finally:
            self._piece = None
            if piece:
                self._changes.append(tuple(piece))

    def _say(self, reason: str) -> None:
        """Make `reason` what the state reports, until it has been reported and a later command has been taken."""
        self._reason, self._shown, self._gated = reason, False, False

    def _collect(self) -> None:
        """Take in what the mixer refused: say why, and stop counting audio it did not take as in memory."""
        while self._failures:
            seq, why = self._failures.popleft()
            self._say(why)
            for cell in [cell for cell, held in self._loaded.items() if held.seq == seq]:
                self._retire(self._loaded.pop(cell))

    def _in_use(self, cell: Cell) -> bool:
        """Whether the cell is playing, fired or armed as far as the audio side has reported, or may be once it has made a change still on its way."""
        _, in_use, applied = self._report
        return cell in in_use or self._touched.get(cell, 0) > applied

    def _read(self, cell: Cell, files: Files) -> _Held:
        """Read a cell's files. One that cannot be read is a stem the cell does not have, and `reason` names it.

        If none can be read the result has no `arrays`: there is nothing to play, and the caller does not hand it to the mixer.
        """
        paths, bars = files
        loops: list[Loop | None] = []
        missing = []
        for path in paths:
            loop = None
            if path is not None:
                try:
                    loop = Loop.make(_samples(Path(path)), bars)
                except ValueError as err:
                    missing.append(str(err))
                if self.reading is not None:
                    self.reading()
            loops.append(loop)
        if not any(loop is not None for loop in loops):
            self._say(f"cell {cell}: none of its files can be read: {'; '.join(missing)}" if missing else f"cell {cell} has no files")
        elif missing:
            self._say(f"cell {cell}: {'; '.join(missing)}")
        return _Held(cell, files, loops)

    def _load(self, cell: Cell, held: _Held) -> None:
        """Queue `held` as the cell's audio, in place of whatever it had."""
        if cell in self._loaded:
            self._retire(self._loaded.pop(cell))
        held.seq = self._touched[cell] = self._queue(self._mixer.load, cell, held.loops)
        self._loaded[cell] = held

    def _ensure(self, cell: Cell) -> bool:
        """Read and load a registered cell's files, unless they are the ones in memory already. Returns whether it has audio to play."""
        files = self._registered[cell]
        held = self._loaded.get(cell)
        if held is not None and held.files == files:
            return True
        held = self._read(cell, files)
        if held.arrays:
            self._load(cell, held)
        return bool(held.arrays)

    def _unfire(self, cell: Cell) -> None:
        """Drop the fire of a cell that turned out to have nothing to play. One the report shows playing is left alone: it keeps the audio it has."""
        if cell[1] not in self._report[0]["decks"][cell[0]]["playing_scenes"]:
            self._unload(cell)

    def _fire(self, cells: list[Cell]) -> None:
        """Fire cells, all of them on one boundary. One with no files registered is passed over; one with nothing that can be read is not launched."""
        cells = [cell for cell in cells if cell in self._registered]
        if not cells:
            return
        snap, _, applied = self._report
        if snap["is_playing"] and self._halted <= applied:
            # The transport is running: the fires go first, so the boundary they wait for does not depend on the disk. A cell whose
            # audio arrives after its boundary joins late and in phase.
            seq = self._queue(self._fire_all, cells)
            for cell in cells:
                self._touched[cell] = seq
            for cell in cells:
                if not self._ensure(cell):
                    self._unfire(cell)
            return
        # The transport is stopped: the last report says so, or a stop has been queued since. (If it has in fact been started in the
        # meantime, this is only a fire made a little later.) The fire is what starts the clock, so every cell's audio has to be in
        # memory before it: the files are read first, and the loads and the fires go over as one piece. Every cell then starts on
        # the transport's first sample, from its top.
        with self._together():
            ready = [cell for cell in cells if self._ensure(cell)]
            if ready:
                seq = self._queue(self._fire_all, ready)
                for cell in ready:
                    self._touched[cell] = seq

    def _unload(self, cell: Cell) -> None:
        """Have the mixer forget a cell: a playing one fades out, a fired one is no longer fired."""
        if cell in self._loaded:
            self._retire(self._loaded.pop(cell))
        self._queue(self._mixer.unload, cell)
        for held in self._retired:
            if held.cell == cell:
                held.asked = True

    def _retire(self, held: _Held) -> None:
        """Keep the samples of audio the mixer has been told to drop until it has dropped it."""
        held.loops = None
        self._retired.append(held)

    def _stop_recording(self) -> None:
        tape, self._tape = self._tape, None
        if tape is None:
            return
        tape.close()
        if tape.error is None:
            self._last_recording = str(tape.path)
        else:
            self._say(f"Recording to {tape.path.name} stopped: {tape.error}")

    def _on_cell(self, cmd: dict) -> None:
        cell = (cmd["deck"], cmd["scene"])
        if cmd["paths"] is None:
            self._registered.pop(cell, None)
            self._unload(cell)
            return
        self._registered[cell] = files = _entry(cmd)
        if self._in_use(cell):  # read now: this is how a playing cell changes its audio, and how a fired one that was waiting gets it
            held = self._read(cell, files)
            if held.arrays:
                self._load(cell, held)
            else:  # nothing to play: a playing cell keeps the audio it has, a waiting one stops waiting
                self._unfire(cell)
        elif cell in self._loaded:  # in memory still, but out of use: those are the old files
            self._unload(cell)

    def _on_fire(self, cmd: dict) -> None:
        self._fire([(cmd["deck"], cmd["scene"])])

    def _on_stop_cell(self, cmd: dict) -> None:
        self._queue(self._stop_cell, (cmd["deck"], cmd["scene"]))

    def _on_fire_scene(self, cmd: dict) -> None:
        self._fire(sorted(cell for cell in self._registered if cell[1] == cmd["scene"]))

    def _on_tempo(self, cmd: dict) -> None:
        tempo = float(cmd["tempo"])
        bar = bar_samples(tempo)
        registered = {(entry["deck"], entry["scene"]): _entry(entry) for entry in cmd["cells"]}
        fresh: dict[Cell, _Held] = {}
        for cell, files in registered.items():
            if not self._in_use(cell):
                continue
            held = self._loaded.get(cell)
            if held is None or held.files != files:
                held = self._read(cell, files)
                if not held.arrays:  # nothing could be read: left out, as a cell with a loop of the wrong length is
                    continue
            misfit = next((loop for loop in held.loops if loop is not None and loop.bars is not None and len(loop.audio) != loop.bars * bar), None)
            if misfit is not None:  # left out, it goes silent at the switch and stays fired; the tempo still changes for the rest
                self._say(f"cell {cell}: a loop of {misfit.bars} bars is {misfit.bars * bar} samples at {tempo} BPM, got {len(misfit.audio)}")
                continue
            fresh[cell] = held
        seq = self._queue(self._mixer.retempo, tempo, {cell: held.loops for cell, held in fresh.items()})
        for cell, held in self._loaded.items():
            if fresh.get(cell) is not held:  # the mixer drops everything it was not given, at the switch
                self._retire(held)
        for cell, held in fresh.items():
            held.seq = self._touched[cell] = seq
        self._loaded, self._registered = fresh, registered

    def _on_record_start(self, cmd: dict) -> None:
        path = Path(cmd["path"])
        if self._tape is not None:
            self._say(f"Already recording to {self._tape.path.name}")
            return
        try:
            self._tape = _Tape(path)
        except Exception as err:  # noqa: BLE001 - whatever stops the file opening, the engine plays on
            self._say(f"Could not record to {path.name}: {_one_line(err)}")

    def _on_record_stop(self, cmd: dict) -> None:
        self._stop_recording()

    def _on_quit(self, cmd: dict) -> None:
        """Nothing for the core to do: `serve` ends when it sees this command."""


# -- what asks the core for audio ----------------------------------------------


class _Timer:
    """Asks the core for a block of audio every block's length of time, on a thread of its own, and throws the audio away."""

    def __init__(self, core: Core):
        self._core = core
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._run, name="fableton-engine-timer", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop asking, and wait for the block being rendered: after this the thread no longer touches the core."""
        self._done.set()
        self._thread.join()

    def _run(self) -> None:
        due = time.monotonic()
        while not self._done.is_set():
            self._core.render(BLOCK)
            due += BLOCK / SR
            ahead = due - time.monotonic()
            if ahead < -1.0:  # far behind (the machine slept): carry on from now rather than race to catch up
                due = time.monotonic()
            self._done.wait(max(0.0, ahead))


class Output:
    """What asks the core for audio: the sound card's stream while one is open, a timer while none is.

    One of the two is always running and never both, so the mixer is driven from one thread at a time, and it keeps taking changes
    and finishing its fades with or without a sound card. The stream runs from the moment the card opens and is never stopped or
    paused for the transport: a stop's fade-out and every gain ramp are only heard if `render` keeps being called.

    While a sound card is asked for and none is open, the core is held: its transport is stopped, and `fire`, `fire_scene` and
    `start` are dropped with the reason the card is missing, so that nothing is running when the card opens and no sound starts by
    itself. Every other command is still taken, and carried out by the timer. The null device is never missing.

    Opening a sound card can take seconds, and nothing else happens on the control side while it does. So each try is announced
    first: `opening` goes True and `announce` is called, for whoever runs this to pass that on before the wait begins. The reason
    changes only when the situation does: a first try, or a try at a card that was open and went away, says "Opening <the card>";
    a failure says why; and further tries at a card that would not open leave that reason standing, until one succeeds.

    When a try is over `catch_up` is called, for whoever runs this to deal with what came in while it went on. If the try opened
    the card, the stream is already running then, but the core is still held and `connected` still False: the card is let into
    use only when `catch_up` returns. So no command that `catch_up` carries out can start the transport. What it carries out is
    its caller's to decide: the engine process takes every command that is waiting in its pipe at that moment, and no other.

    All of its methods are called from the control side; only the stream's callback runs on the sound card's thread.

    Attributes:
        connected: The sound card's stream is open and the transport may be started on it. Always True for the null device.
        reason: Why it is not connected, or None.
        name: The sound card in use, or while there is none the one that was asked for.
        opening: A try at opening the sound card is under way. True from just before `announce` is called until the try is over.
        announce: If set, called just before each try at opening the sound card, the look for new cards included.
        catch_up: If set, called just after each try, whichever way it went, with `opening` False again. What it raises comes out
            of `service`; a card the try opened is let into use all the same.
    """

    def __init__(self, core: Core, device: str | None):
        """Start rendering on a timer. `device` is a sound card's name or index, None for the default output, or `"null"` for none: `service` opens it."""
        self.connected = device == NULL_DEVICE
        self.reason: str | None = None if self.connected else "Audio engine is starting"
        self.name = device
        self.opening = False
        self.announce: Callable[[], None] | None = None
        self.catch_up: Callable[[], None] | None = None
        self._core = core
        self._device = device
        self._stream = None
        self._closed = False
        self._tried = False  # PortAudio lists the sound cards once, when it starts: every try after the first has it look again
        self._failed = False  # whether the last try at the card failed, and no card has been open since
        self._retry_at = 0.0
        self._calls = 0  # blocks the stream has asked for; counted on the sound card's thread
        self._counted = 0  # `_calls` when `service` last saw it move
        self._moved_at: float | None = None  # and when that was; None until `service` has looked at a newly opened stream once
        if not self.connected:
            core.hold(self.reason)
        self._timer: _Timer | None = _Timer(core)  # None while the stream is open, and once closed

    def service(self, now: float | None = None) -> None:
        """Open the sound card if it is time to try, and notice when an open one has gone. Call it several times a second. It raises
        nothing of its own: only what `catch_up` raises comes out of it.

        A sound card that goes away, or cannot be opened, stops the transport, leaving the cells that were playing armed, and is
        tried again every `RETRY_S` seconds.
        """
        if self._device == NULL_DEVICE or self._closed:
            return
        clock = time.monotonic if now is None else lambda: now  # `now` is for tests: the time it is taken to be throughout this call
        if self._stream is not None:
            lost = self._lost(clock())
            if lost is not None:
                self._shut()
                self._missing(f"Audio device {self.name!r} stopped: {lost}", clock())
                self._timer = _Timer(self._core)
        elif clock() >= self._retry_at:
            self.opening = True
            if not self._failed:  # a first try is news. Another try at a card that would not open is not: the reason it would not stays
                self.reason = f"Opening {self.name or 'the default output'}"
            opened = None
            try:
                if self.announce is not None:
                    self.announce()
                opened = self._open()
            except Exception as err:  # noqa: BLE001 - no card, no PortAudio, a card in use: say so and try again later
                asked = "the default audio device" if self._device is None else f"audio device {self._device!r}"
                self._missing(f"Can't open {asked}: {_one_line(err)}", clock())  # the wait runs from the end of the try, which may itself have taken a while
                self._failed = True
            finally:
                self.opening = False
            try:
                if self.catch_up is not None:
                    self.catch_up()
            finally:
                if opened is not None:  # only now is the card in use: from here on the transport can be started
                    self.connected, self.reason, self.name = True, None, opened
                    self._core.hold(None)

    def _missing(self, reason: str, now: float) -> None:
        """There is no open sound card: say why, keep the transport stopped, and try again in a while."""
        self.connected, self.reason, self._retry_at = False, reason, now + RETRY_S
        self._core.hold(reason)

    def close(self) -> None:
        """Stop asking the core for audio, for good."""
        self._closed = True
        if self._stream is not None:
            self._shut()
        if self._timer is not None:
            self._timer.stop()
            self._timer = None
        self.connected = False

    def _open(self) -> str:
        """Open the sound card's stream and have it render in the timer's place, with the core still held. Returns the card's name."""
        import sounddevice as sd  # here, not at the top: only a real sound card needs PortAudio

        if self._tried:
            _rescan(sd)
        self._tried = True
        device = int(self._device) if self._device is not None and self._device.isdigit() else self._device
        stream = sd.OutputStream(samplerate=SR, blocksize=BLOCK, device=device, channels=2, dtype="float32", latency="low", callback=self._callback)
        try:
            name = str(sd.query_devices(stream.device, "output")["name"])
        except Exception:  # noqa: BLE001 - the stream is open; only its name is not known
            name = self._device or "default"
        self._timer.stop()  # nothing renders now, until the stream does
        self._timer = None
        # Nothing may be running when the card comes in. The transport has been stopped since the card went missing, and commands
        # that start it have been dropped; this stop makes sure of it whatever came before, and is made here, with its fade
        # rendered into nothing, rather than by the stream's first block.
        self._core.hold(self.reason or "The sound card is being opened")
        self._core.render(BLOCK)
        try:
            stream.start()
        except Exception:
            with contextlib.suppress(Exception):
                stream.close()
            self._timer = _Timer(self._core)
            raise
        self._stream, self._counted, self._moved_at, self._failed = stream, self._calls, None, False
        return name

    def _callback(self, outdata: np.ndarray, frames: int, when: object, status: object) -> None:
        """Runs on the sound card's thread, once a block."""
        if getattr(status, "output_underflow", False):
            self._core.underruns += 1
        outdata[:] = self._core.render(frames)
        self._calls += 1

    def _lost(self, now: float) -> str | None:
        """Why the open stream has to be given up, or None while it is asking for audio."""
        try:
            active = self._stream.active
        except Exception as err:  # noqa: BLE001 - a stream that cannot even be asked is no stream to play through
            return f"its stream failed: {_one_line(err)}"
        if not active:
            return "its stream ended"
        if self._moved_at is None or self._calls != self._counted:
            # The stall clock starts at the first look at a new stream, not when its open began: opening can take longer than
            # `STALL_S`, and the card cannot have asked for anything while it was still being opened.
            self._counted, self._moved_at = self._calls, now
        elif now - self._moved_at > STALL_S:
            return "it stopped asking for audio"
        return None

    def _shut(self) -> None:
        """Close the stream. PortAudio has stopped calling back by the time this returns."""
        stream, self._stream = self._stream, None
        with contextlib.suppress(Exception):
            stream.abort()
        with contextlib.suppress(Exception):
            stream.close()


def _rescan(sd) -> None:
    """Have PortAudio look for sound cards again. It lists them once, when it starts, so one plugged in since is not there to be
    opened or listed until it is started afresh. Only for when no stream is open: starting afresh closes them all."""
    with contextlib.suppress(Exception):
        sd._terminate()
    with contextlib.suppress(Exception):
        sd._initialize()


def list_devices() -> list[dict]:
    """The sound cards audio can be sent to, as `{"index": int, "name": str, "default": bool}`; `default` marks the one used when none is asked for.

    PortAudio is made to look again first, so the list is as of now. That closes any stream this process has open: call it from
    the backend, never from inside the engine process.
    """
    import sounddevice as sd  # here, not at the top: only a real sound card needs PortAudio

    _rescan(sd)
    default = sd.default.device[1]
    return [{"index": index, "name": str(info["name"]), "default": index == default} for index, info in enumerate(sd.query_devices()) if info["max_output_channels"] > 0]


# -- the process ---------------------------------------------------------------


class _Quit(Exception):
    """The backend has told the engine to quit."""


def serve(conn: Connection, device: str | None) -> None:
    """Run the engine on this thread until it is told to quit or the other end of `conn` has gone.

    Commands come in on `conn` and `{"type": "state", "state": ...}` goes out: the core's snapshot plus `connected`, `device` and,
    while there is no sound card, the reason for that. One goes out for each snapshot the audio side takes (21.5 a second), and every
    `PUBLISH_S` seconds if none is being taken. While a command is reading loop files this loop is not turning, so the state also
    goes out from inside the load, between files, whenever `ALIVE_S` has passed since the last: a long load is not silence.

    Opening a sound card stops the loop too, for as long as the card takes, and nothing can be sent from inside that. So a state
    goes out the moment the engine starts, before the card is tried, and one goes out just before every try with, beside the
    state, `"opening": True`: the mark that the silence that follows is an open, not a hang. The state itself has the same fields
    whether or not the mark is there, and on another try at a card that would not open it is the same state as before, so that a
    card that stays missing changes nothing a listener is told.

    The moment a try is over, whichever way it went, a state goes out without the mark, before anything else is done: what the
    backend heard last is then never the mark, and a silence that follows is judged as any other. Then every command that is
    waiting in the pipe by then is carried out, with the transport still held even if the card has opened, and only after that
    does the state say `connected`. So no command that was already in the pipe when the try ended can start the transport. A
    command the client had not yet written to the pipe (it was still in the client's outbox) is not among them: it is read once
    the hold is lifted, and carried out like any other.
    """
    core = Core()
    core.snapshot_frames = SNAPSHOT_FRAMES
    output = Output(core, device)
    sent_at = 0.0  # when the last state went up the pipe

    def send(state: dict) -> None:
        nonlocal sent_at
        message = {"type": "state", "state": {**state, "connected": output.connected, "reason": output.reason or state["reason"], "device": output.name}}
        if output.opening:
            message["opening"] = True
        conn.send(message)
        sent_at = time.monotonic()

    def aside() -> None:
        """From inside something that keeps this thread from the loop below: send the state as the audio side last left it."""
        with contextlib.suppress(OSError):  # the backend has gone: the loop finds that out when it turns again
            send(core.peek())

    def still_here() -> None:
        """Between the files of a load: send the state, if it has been a while since one went out."""
        if time.monotonic() - sent_at >= ALIVE_S:
            aside()

    def take() -> None:
        """Carry out the next command on the pipe."""
        cmd = conn.recv()
        if isinstance(cmd, dict) and cmd.get("op") == "quit":
            raise _Quit
        core.handle(cmd)

    def catch_up() -> None:
        """A try at the sound card is over: say so, then carry out what is waiting in the pipe. The transport is held until
        this returns, also when the try opened the card, so none of it can start anything."""
        send(core.peek())
        while conn.poll(0):
            take()

    core.reading = still_here
    output.announce = aside
    output.catch_up = catch_up
    try:
        send(core.snapshot())  # at once, before the sound card is tried: the backend hears that the process is up
        sent, due = core.snapshots, time.monotonic() + PUBLISH_S
        while True:
            if conn.poll(POLL_S):
                take()
            output.service()
            now = time.monotonic()
            if core.snapshots != sent or now >= due:
                sent, due = core.snapshots, now + PUBLISH_S
                send(core.snapshot())
    except (_Quit, EOFError, OSError):
        pass  # told to quit, or the backend has gone: end with it, so that no engine is left running on its own
    finally:  # however it ends, a quit, a signal or an error: the recording first, since that is what would be lost
        core.close()
        output.close()
        conn.close()


def _terminated(signum: int, frame: object) -> None:
    """Told to terminate: leave `serve` by way of its `finally`, so that a recording is finished and the stream closed first."""
    raise SystemExit(128 + signum)


def run(conn: Connection, device: str | None) -> None:
    """The engine process's entry point: `serve`, in a process set up for it.

    Args:
        conn: This end of the pipe to the backend.
        device: A sound card's name or index, None for the default output, or `"null"` to render on a timer with no sound card.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C in the terminal reaches this process too; the backend decides when the engine stops
    signal.signal(signal.SIGTERM, _terminated)
    sys.setswitchinterval(SWITCH_S)
    serve(conn, device)
