"""Putting a track's stems onto a deck of the audio engine, firing them, and keeping `engine_slots` and the engine's cells in agreement.

`engine_slots` is the engine's own grid, and every slot statement here names it. The `slots` table is the Live backend's: what Live
holds clips for. Nothing here reads or writes it, so playing on the engine changes nothing about what Live's grid shows. The engine's
grid began as a copy of it, made once by migration 0005.

The loops a slot plays follow from its track, phrase, length, pitch and the session's bar length, and the names of the files carry all
of those (`stretch.loop_path`). So what a slot should have registered can be worked out at any time and compared with what the engine
has: that is how a tempo change, a restart and an emptied cache folder are all put right. A track with a tempo is cut into phrase
slices (`library/deckfiles.py`) and each slice is stretched to a whole number of session bars. A track with none is decoded whole,
shifted if the slot has a pitch, and loops at its own length.

A file in the cache is only used while it can still be what its name says. A loop has to be exactly the length its bars come to and no
older than its slice, and a slice the length the track's tempo gives; otherwise it is made again under the same name, and every cell
the engine has under that name is registered again, which makes the engine read the file again: a playing cell changes to the new
audio on the next bar line and plays on. That covers a track analysed again with another tempo. Known limit: a phrase whose start has
moved while the tempo stayed the same is not noticed, and the old slice and its loops go on being used. Cached slices are never
deleted here: a Live set may have them open.

Whatever makes loop files or changes a cell holds one lock while it does: a load, a pitch change, and each slot of a restore or a tempo
change in turn, so a load or a fire that comes in the middle of a tempo change waits for one slot, not for all of them. The engine is
always told before `engine_slots` is written, so when the engine cannot be reached (`EngineUnavailable`, which every function here lets
through unchanged) the row still says what the engine has.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path

import soundfile as sf

from fableton.engine.client import Engine, Registered
from fableton.engine.mixer import Cell, bar_samples
from fableton.engine.state import DECKS, SCENES
from fableton.engine.stretch import StretchError, loop_path, prune_loops, session_bars, stretch_many
from fableton.jobs import enqueue
from fableton.library.deckfiles import PHRASE_BARS, PITCH_RANGE, DeckLoadError, cache_dir, frame_count, frames_and_date, mix_cache_dir, phrase_start, prepare_files, slice_frames, sources
from fableton.library.separate import STEM_FILES
from fableton.library.slices import SliceError, slice_path, whole_file

log = logging.getLogger(__name__)

Loops = tuple[list[Path | None], int | None]  # a cell as the engine registers it: a file for each of the four stems, and their length in session bars (None: no grid)

LOAD_BARS = (PHRASE_BARS, 2 * PHRASE_BARS)  # the slice lengths a deck can be loaded with
FIRE_TRIES = 3  # how often a fire is sent again when a tempo change made the engine forget the cell just before it


class _FairLock:
    """A lock that a thread cannot take back ahead of one that is waiting for it.

    A plain `threading.Lock` goes to whoever asks first once it is free, and a thread that releases it and asks again at once (a
    tempo change does, slot after slot) often has it back before a waiting thread has woken up, several times in a row. A fire
    with loops of its own to stretch, or a load, would then wait for slot after slot of the tempo change. Here whoever waits for
    the lock holds a gate that everyone has to pass first, so the thread that asks again queues behind it: the wait is for one slot.

    It is not re-entrant: a thread that asks for it while it holds it waits for itself, for good.
    """

    def __init__(self) -> None:
        self._gate = threading.Lock()
        self._lock = threading.Lock()

    def __enter__(self) -> None:
        with self._gate:
            self._lock.acquire()

    def __exit__(self, *exc: object) -> None:
        self._lock.release()


class _SourceMissing(DeckLoadError):
    """A file a slot's loops are made from is not there: deleted, or on a drive that is not mounted."""


SLOTS_TABLE = "engine_slots"  # the engine's own grid: the one slot table the statements below name, and the one its backend has listed and searched
_RELOAD = "This deck's last load failed. Reload it before launching."
_LOAD_LOCK = _FairLock()  # one slot at a time, from any thread: its files are made, the engine is told and its row is written with no other in between
# A slot together with its track: all that decides which loops it plays.
_SLOT = (
    "select s.deck, s.scene, s.track_id, s.phrase_index, s.bars, s.pitch, s.state, s.stems_loaded, t.path, t.content_hash, t.bpm, t.phrase_s, t.stems_dir, t.stems_state"
    " from engine_slots s join tracks t on t.id = s.track_id"
)
_WRITE = (
    "insert into engine_slots (deck, scene, track_id, phrase_index, bars, pitch, state, stems_loaded) values (?, ?, ?, ?, ?, ?, ?, ?)"
    " on conflict(deck, scene) do update set track_id = excluded.track_id, phrase_index = excluded.phrase_index, bars = excluded.bars,"
    " pitch = excluded.pitch, state = excluded.state, stems_loaded = excluded.stems_loaded"
)


def _always() -> bool:
    return True


def _one_line(err: Exception) -> str:
    return " ".join(str(err).split()) or type(err).__name__


def _check_scene(scene: int) -> None:
    if not 0 <= scene < SCENES:
        raise ValueError(f"Scene must be between 0 and {SCENES - 1}")


def _check_cell(deck: int, scene: int) -> None:
    if not 0 <= deck < DECKS:
        raise ValueError(f"Deck must be between 0 and {DECKS - 1}")
    _check_scene(scene)


def _target(engine: Engine) -> float:
    """The tempo loops are cut for: the one that has been asked for, which the engine may not have switched to yet. `engine.bar` is its bar length."""
    return engine.latest().tempo_target


def _in_use(engine: Engine) -> list[Cell]:
    """The cells that are playing, then those that are fired and waiting, as the engine last reported them."""
    decks = list(enumerate(engine.latest().decks))
    playing = [(deck, scene) for deck, state in decks for scene in state.playing_scenes]
    return playing + [(deck, scene) for deck, state in decks for scene in state.fired_scenes if (deck, scene) not in playing]


def _slot(conn: sqlite3.Connection, deck: int, scene: int) -> sqlite3.Row | None:
    return conn.execute(_SLOT + " where s.deck = ? and s.scene = ?", (deck, scene)).fetchone()


def _ok_cells(conn: sqlite3.Connection) -> list[Cell]:
    return [(row["deck"], row["scene"]) for row in conn.execute("select deck, scene from engine_slots where state = 'ok' order by deck, scene")]


def _whole_path(folder: Path, label: str, pitch: int = 0) -> Path:
    """Where a track with no grid is kept decoded, and where it is kept shifted by `pitch` semitones."""
    return folder / (f"whole-{label}-{pitch}.wav" if pitch else f"whole-{label}.wav")


def _wanted(track: sqlite3.Row, phrase_index: int, bars: int, pitch: int, tempo: float) -> Loops:
    """The loops a slot plays at `tempo`: where each stem's file is, made or not, and their length in session bars. Reads and writes nothing.

    Raises:
        DeckLoadError: there is no such loop: `bars` is below 1.
    """
    srcs, _ = sources(track)
    folder = cache_dir(track)
    paths: list[Path | None] = [None] * len(STEM_FILES)
    bpm = float(track["bpm"] or 0.0)
    if bpm <= 0:  # no grid: the whole file, at its own length
        for stem, label, _ in srcs:
            paths[stem] = _whole_path(folder, label, pitch)
        return paths, None
    try:
        session = session_bars(bpm, tempo, bars)
    except StretchError as err:
        raise DeckLoadError(str(err)) from err
    _, phrase_index = phrase_start(track, phrase_index)
    for stem, label, _ in srcs:
        paths[stem] = loop_path(folder, phrase_index, label, bar_samples(tempo), pitch, bars)
    return paths, session


def _date(path: Path) -> int | None:
    """When a file was last written, in ns, or None if it is not there."""
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


def _usable(loop: Path, n_samples: int, not_before: int | None) -> bool:
    """Whether a file in the cache can be played as it is: it holds exactly `n_samples` frames and is no older than the file it was made from.

    `not_before` is the date of that file. None: it has gone, there is nothing for the loop to be older than, and its length decides.
    """
    found = frames_and_date(loop)
    return found is not None and found[0] == n_samples and (not_before is None or found[1] >= not_before)


def _good(track: sqlite3.Row, phrase_index: int, bars: int, pitch: int, tempo: float, loops: Loops) -> bool:
    """Whether every file of a slot's loops is on disk and can be played as it is. It costs one `stat` for each loop and each slice, and one look at a file's header the first time.

    A loop has to be `_usable` against its slice, and the slice the length the track's tempo gives: after a track is analysed
    again with another tempo, the slice is not. A slice that has gone is not held against its loop, and what a slice was cut
    from is not looked at, so a slot whose stems have been deleted still plays from its cache.
    """
    paths, session = loops
    srcs, _ = sources(track)
    folder = cache_dir(track)
    if session is None:
        for stem, label, _ in srcs:
            whole = frames_and_date(_whole_path(folder, label))
            if not pitch or whole is None:  # the decoded file is what is played; or it has gone, and the shifted one is all there is
                if frames_and_date(paths[stem]) is None:
                    return False
            elif not _usable(paths[stem], *whole):
                return False
        return True
    _, phrase_index = phrase_start(track, phrase_index)
    n_samples, cut = session * bar_samples(tempo), slice_frames(float(track["bpm"]), bars)
    for stem, label, _ in srcs:
        piece = slice_path(folder, phrase_index, label, bars)
        found = frames_and_date(piece)
        if (found is None and os.path.exists(piece)) or (found is not None and found[0] != cut):  # a slice that cannot be read, or one cut at another tempo
            return False
        if not _usable(paths[stem], n_samples, None if found is None else found[1]):
            return False
    return True


def _stamps(paths: list[Path | None]) -> list[int | None]:
    """When each of a cell's files was last written (None: not there, or no such stem). Two of these tell whether any was written in between."""
    return [None if path is None else _date(path) for path in paths]


def _make(track: sqlite3.Row, phrase_index: int, bars: int, pitch: int, tempo: float) -> tuple[Loops, bool, bool]:
    """Write whichever of a slot's files are missing or out of date.

    Returns:
        The slot's loops; whether any of their files was written; and whether one that was there was written again under its name.

    Raises:
        _SourceMissing: a file the slot is made from is not there (the message names it).
        DeckLoadError: something could not be cut, decoded, stretched or written.
    """
    srcs, _ = sources(track)
    for _, _, src in srcs:
        if not os.path.exists(src):  # False also for a folder or share that cannot be looked into (Path.exists raises on 3.12)
            raise _SourceMissing(f"File not found: {src.name}")
    labels = {stem: label for stem, label, _ in srcs}
    try:
        files, _ = prepare_files(track, phrase_index, bars)  # the slices of a track with a tempo; the sources themselves of one without
        paths, session = _wanted(track, phrase_index, bars, pitch, tempo)
        before = _stamps(paths)
        if session is None:
            jobs = []
            for stem, src in files:  # the engine reads with soundfile, which cannot open every format: it is never given the source itself
                whole = _whole_path(cache_dir(track), labels[stem])
                if frame_count(whole) is None or whole.stat().st_mtime < src.stat().st_mtime:
                    whole_file(src, whole)
                n_samples = frame_count(whole)
                if n_samples is None:
                    raise DeckLoadError(f"Could not read {whole.name}")
                if pitch:
                    jobs.append((whole, paths[stem], n_samples, pitch, labels[stem]))
        else:
            n_samples = session * bar_samples(tempo)
            jobs = [(piece, paths[stem], n_samples, pitch, labels[stem]) for stem, piece in files]
        todo = [job for job in jobs if not _usable(job[1], job[2], _date(job[0]))]
        for job in todo:
            job[1].unlink(missing_ok=True)  # out of date: gone first, so that it is stretched again whatever its date says
        if todo:
            stretch_many(todo)  # a deck's stems together
        for made_from, loop, *_ in todo:
            dated = made_from.stat().st_mtime_ns
            if loop.stat().st_mtime_ns < dated:  # what it was made from is dated in the future (a clock that was set back): without this it would be stretched again at every look
                os.utime(loop, ns=(dated, dated))
    except DeckLoadError:
        raise
    except (SliceError, StretchError, sf.SoundFileError, OSError) as err:  # a cache folder that cannot be written is the slot's failure too, not a crash
        raise DeckLoadError(_one_line(err)) from err
    after = _stamps(paths)
    return (paths, session), after != before, any(was is not None and now != was for was, now in zip(before, after))


def _ready(track: sqlite3.Row, phrase_index: int, bars: int, pitch: int, tempo: float) -> tuple[Loops, bool, bool]:
    """A slot's loops at `tempo`, made if they are not all `_good`; with what `_make` says was written (nothing, if they were).

    Raises:
        DeckLoadError: as `_make`.
    """
    loops = _wanted(track, phrase_index, bars, pitch, tempo)
    if _good(track, phrase_index, bars, pitch, tempo, loops):
        return loops, False, False
    return _make(track, phrase_index, bars, pitch, tempo)


def _slot_loops(row: sqlite3.Row, tempo: float) -> Loops | None:
    """The loops the slot in `row` plays at `tempo`, or None if its row asks for a length no loop has."""
    try:
        return _wanted(row, row["phrase_index"], row["bars"], row["pitch"], tempo)
    except DeckLoadError:
        return None


def _stems(loops: Loops) -> int:
    return sum(path is not None for path in loops[0])


def _give(engine: Engine, deck: int, scene: int, loops: Loops, again: bool) -> None:
    """Register a cell's loops. With `again`, files of them were out of date and have just been written again under their names.

    Registering a cell makes the engine read its files again, also when the paths are the ones it had: a cell that is playing
    changes to what was read on the next bar line and plays on, and one that is not is read afresh when it is next fired. So
    every other cell that has these very files (the same track on another deck) is registered again with them too. No cell is
    unregistered for it: a deck does not go silent because its cache was repaired.
    """
    if again:
        for cell, had in list(engine.registered.items()):
            if had[0] == loops[0] and cell != (deck, scene):
                engine.register(*cell, *loops)
    engine.register(deck, scene, *loops)


def _fail(conn: sqlite3.Connection, engine: Engine, deck: int, scene: int) -> None:
    """Empty the cell, then mark its slot failed. The engine first: if it cannot be reached the row is left as it was, and still says what the engine has."""
    engine.register(deck, scene, None, None)
    conn.execute("update engine_slots set state = 'failed', stems_loaded = 0 where deck = ? and scene = ?", (deck, scene))


def _settle(
    conn: sqlite3.Connection,
    engine: Engine,
    deck: int,
    scene: int,
    tempo: float | None = None,
    is_current: Callable[[], bool] = _always,
    register: bool = True,
    spare_missing: bool = False,
) -> Loops | None:
    """Make whatever loops a slot lacks for `tempo` (the engine's target if None) and register them if the engine has others.

    One slot, under the lock. `is_current` is asked before anything is stretched and again before the engine or `engine_slots` is touched:
    once it says no, nothing more is done for this slot. With `register` False the loops are only made: a tempo change does that
    for the cells in use, which the engine is then given all at once. (Loops made again under the names the engine already has
    for the cell are registered again all the same, so that it reads them.)

    Returns:
        The slot's loops; None for an empty slot, or when `is_current` said no before anything was done.

    Raises:
        DeckLoadError: the slot is marked failed; or its loops cannot be made, and then (if `is_current`) it has been unregistered
            and marked failed. With `spare_missing`, a slot whose source files are not there is unregistered but left `ok`.
    """
    with _LOAD_LOCK:
        row = _slot(conn, deck, scene)
        if row is None:
            return None
        if row["state"] == "failed":
            raise DeckLoadError(_RELOAD)
        if not is_current():
            return None
        try:
            loops, wrote, again = _ready(row, row["phrase_index"], row["bars"], row["pitch"], _target(engine) if tempo is None else tempo)
        except DeckLoadError as err:
            if is_current():
                if spare_missing and isinstance(err, _SourceMissing):
                    engine.register(deck, scene, None, None)
                    log.warning("Cell (%d, %d) is left unregistered until its files are back: %s", deck, scene, err)
                else:
                    _fail(conn, engine, deck, scene)
                    log.warning("Cell (%d, %d) is marked failed: %s", deck, scene, err)
            raise
        if is_current():
            had = engine.registered.get((deck, scene))
            if (again and had is not None and had[0] == loops[0]) or (register and (wrote or had != loops)):
                _give(engine, deck, scene, loops, again)
            if engine.registered.get((deck, scene)) == loops and _stems(loops) != row["stems_loaded"]:  # the track's stems arrived, or went, since the slot was loaded
                conn.execute("update engine_slots set stems_loaded = ? where deck = ? and scene = ?", (_stems(loops), deck, scene))
        return loops


def _ensured(conn: sqlite3.Connection, engine: Engine, deck: int, scene: int) -> Loops | None:
    """`ensure_loops`, giving back the loops the slot has registered afterwards, or None for an empty slot."""
    row = _slot(conn, deck, scene)
    if row is not None and row["state"] == "ok":
        tempo = _target(engine)
        loops = _slot_loops(row, tempo)
        if loops is not None and engine.registered.get((deck, scene)) == loops and _good(row, row["phrase_index"], row["bars"], row["pitch"], tempo, loops):
            return loops  # in place: answered without the lock, so without waiting for a load on another deck
    return _settle(conn, engine, deck, scene)


def load_deck(conn: sqlite3.Connection, engine: Engine, deck: int, scene: int, track_id: int, phrase_index: int = 0, bars: int = PHRASE_BARS, pitch: int = 0) -> dict:
    """Load a track onto `deck`/`scene`: a loop for each stem, cut from the phrase, stretched to the session tempo and shifted by `pitch` semitones.

    A track whose stems are not ready loads its full mix as stem 0, and its separation is queued. One with no tempo is decoded whole
    and loops at its own length. Everything is cut and stretched before the engine is told or `engine_slots` is written, and loads are
    serialized. A playing cell changes to the new loops on the next bar line and plays on.

    A load that cannot be done takes nothing away from a slot that is loaded: the cell keeps its loops and the row stays as it
    was, so a deck that is playing plays on. (A reload of the playing scene is what the Left and Right keys send.) Only a slot
    that was empty, or marked failed already, is marked failed for it.

    Args:
        phrase_index: Which phrase of the track; held to the phrases it has.
        bars: The length of the slice, 8 or 16. It lands on that many session bars, or half or double, whichever needs the least stretch.
        pitch: Semitones, -12 to 12.

    Returns:
        {"deck", "scene", "track_id", "stems_loaded", "pending_stems"}.

    Raises:
        ValueError: `deck` or `scene` is outside 0 to 7, `bars` is not 8 or 16, or `pitch` is outside -12 to 12. Nothing is changed.
        DeckLoadError: there is no such track (nothing is changed); or a source file is missing or the loops could not be made.
            Then a slot whose row says `ok` is left as it was, cell and row; one that was empty or failed has had its cell
            unregistered and its row written as failed, with the track that was asked for and no stems loaded.
        EngineUnavailable: the engine could not be told. `engine_slots` is as it was.
        sqlite3.Error: the slot could not be written. The cell has been given back what it had before: nothing, for a slot that
            had no loops registered.
    """
    _check_cell(deck, scene)
    if bars not in LOAD_BARS:
        raise ValueError(f"Bars must be {LOAD_BARS[0]} or {LOAD_BARS[1]}")
    if not -PITCH_RANGE <= pitch <= PITCH_RANGE:
        raise ValueError(f"Pitch must be between -{PITCH_RANGE} and {PITCH_RANGE} semitones")
    with _LOAD_LOCK:
        track = conn.execute("select * from tracks where id = ?", (track_id,)).fetchone()
        if track is None:
            raise DeckLoadError(f"No track {track_id}")
        try:
            if track["missing"]:
                raise DeckLoadError(f"File is missing: {Path(track['path']).name}")
            loops, _, again = _make(track, phrase_index, bars, pitch, _target(engine))
        except DeckLoadError:
            held = conn.execute("select state from engine_slots where deck = ? and scene = ?", (deck, scene)).fetchone()
            if held is None or held["state"] != "ok":  # nothing here could be played: the cell is emptied, then the row says failed, and for which track
                engine.register(deck, scene, None, None)
                conn.execute(_WRITE, (deck, scene, track_id, phrase_index, bars, pitch, "failed", 0))
            raise  # a slot that is loaded is left alone, cell and row: what it plays is still what its row says
        had = engine.registered.get((deck, scene))
        _give(engine, deck, scene, loops, again)
        try:
            conn.execute(_WRITE, (deck, scene, track_id, phrase_index, bars, pitch, "ok", _stems(loops)))
        except sqlite3.Error:
            # The row still says what the slot held, so the cell goes back to that. For a slot that held nothing that means
            # unregistered: a cell with no row to answer for it would still be played by a scene fire.
            engine.register(deck, scene, *(had or (None, None)))
            raise
    pending = sources(track)[1]
    if pending:
        conn.execute("update tracks set stems_state = 'queued' where id = ? and stems_state in ('none', 'failed')", (track_id,))
        enqueue(conn, "separate", track_id=track_id)
    return {"deck": deck, "scene": scene, "track_id": track_id, "stems_loaded": _stems(loops), "pending_stems": pending}


def clear_slot(conn: sqlite3.Connection, engine: Engine, deck: int, scene: int) -> None:
    """Unregister the slot's cell, which stops it if it is playing, and delete its row from `engine_slots`.

    Its cached files are left: `restore_slots` prunes the loops no slot plays.

    Raises:
        ValueError: `deck` or `scene` is outside 0 to 7.
        EngineUnavailable: the engine could not be told. The row is kept.
    """
    _check_cell(deck, scene)
    with _LOAD_LOCK:
        engine.register(deck, scene, None, None)
        conn.execute("delete from engine_slots where deck = ? and scene = ?", (deck, scene))


def set_pitch(conn: sqlite3.Connection, engine: Engine, deck: int, scene: int, semitones: int) -> None:
    """Shift the slot's stems together, within -12..12 semitones: its loops are stretched again at that pitch and registered in place of the old ones.

    A slot that is empty, or marked failed, has nothing to shift and is left alone. A playing cell changes on the next bar line.

    Raises:
        ValueError: `semitones` is outside -12 to 12, or `deck` or `scene` outside 0 to 7.
        DeckLoadError: the shifted loops could not be made. The slot keeps the pitch and the loops it had.
        EngineUnavailable: the engine could not be told. `engine_slots` is as it was.
    """
    _check_cell(deck, scene)
    if not -PITCH_RANGE <= semitones <= PITCH_RANGE:
        raise ValueError(f"Pitch must be between -{PITCH_RANGE} and {PITCH_RANGE} semitones")
    with _LOAD_LOCK:
        row = _slot(conn, deck, scene)
        if row is None or row["state"] != "ok":
            return
        loops, wrote, again = _ready(row, row["phrase_index"], row["bars"], semitones, _target(engine))
        if wrote or engine.registered.get((deck, scene)) != loops:
            _give(engine, deck, scene, loops, again)
        conn.execute("update engine_slots set pitch = ?, stems_loaded = ? where deck = ? and scene = ?", (semitones, _stems(loops), deck, scene))


def ensure_loops(conn: sqlite3.Connection, engine: Engine, deck: int, scene: int) -> bool:
    """Make sure the slot's loops for `engine.bar` and its pitch exist on disk and are what the engine has registered, stretching if not.

    After a tempo change that has not reached the slot yet, with the cache folder emptied, or with a cache left over from a
    tempo the track no longer has, it puts the slot right. A slot that is in place already is answered at once, without waiting
    for a load on another deck. Loops in the cache that are still good are used even when the files they were made from have gone.

    To fire a cell use `fire_cell`, which also makes sure that a tempo change did not come between this check and the fire.

    Returns:
        False for an empty slot, True for one that is ready to fire.

    Raises:
        ValueError: `deck` or `scene` is outside 0 to 7.
        DeckLoadError: the slot is marked failed and has to be loaded again; or loops are missing and cannot be made (a source file
            is gone, and the message names it), and then the cell has been unregistered and the slot marked failed.
        EngineUnavailable: the engine could not be told. `engine_slots` is as it was.
    """
    _check_cell(deck, scene)
    return _ensured(conn, engine, deck, scene) is not None


def _fire(conn: sqlite3.Connection, engine: Engine, deck: int, scene: int, tries: int) -> Loops | None:
    """Make sure of a slot's loops and fire its cell; again, up to `tries` times in all, while the engine turns out not to have had the cell under those loops.

    Returns:
        The loops the cell was fired with; None for an empty slot, for which nothing is sent.
    """
    loops = None
    for _ in range(tries):
        loops = _ensured(conn, engine, deck, scene)
        if loops is None:
            return None
        engine.send("fire", deck=deck, scene=scene)
        if engine.registered.get((deck, scene)) == loops:
            return loops
    log.warning("Cell (%d, %d) was fired, and each time the engine had been made to forget it first", deck, scene)
    return loops


def fire_cell(conn: sqlite3.Connection, engine: Engine, deck: int, scene: int) -> int:
    """Fire the slot's cell, with its loops made sure of first, and make sure the engine still had the cell when the fire reached it.

    A tempo change makes the engine forget every cell it is not given loops for. If one comes between the check and the fire,
    the engine drops the fire without a word. So afterwards the cell has to be registered still with the loops that were checked;
    if it is not, the loops are made sure of and the cell fired again, `FIRE_TRIES` times in all. The deck lock is only taken
    when loops have to be made: the fire of a slot that is in place waits for nothing.

    Returns:
        The slot's `stems_loaded`: how many stems were fired. 0 for an empty slot, for which nothing is sent.

    Raises:
        ValueError: `deck` or `scene` is outside 0 to 7.
        DeckLoadError: as `ensure_loops`. Nothing is sent.
        EngineUnavailable: the engine could not be told, or (for a fire) its sound card is not open.
    """
    _check_cell(deck, scene)
    loops = _fire(conn, engine, deck, scene, FIRE_TRIES)
    return 0 if loops is None else _stems(loops)


def stop_cell(conn: sqlite3.Connection, engine: Engine, deck: int, scene: int) -> int:
    """Stop the slot's cell on the next quantize boundary. Its loops are not looked at: stopping needs none.

    Returns:
        The slot's `stems_loaded`. 0 for an empty slot, for which nothing is sent.

    Raises:
        ValueError: `deck` or `scene` is outside 0 to 7.
        EngineUnavailable: the engine could not be told.
    """
    _check_cell(deck, scene)
    row = conn.execute("select stems_loaded from engine_slots where deck = ? and scene = ?", (deck, scene)).fetchone()
    if row is None:
        return 0
    engine.send("stop_cell", deck=deck, scene=scene)
    return int(row["stems_loaded"])


def fire_scene(conn: sqlite3.Connection, engine: Engine, scene: int) -> None:
    """Fire every slot of a scene on one boundary, with the loops of each made sure of first.

    A slot whose loops cannot be made is left unregistered and marked failed, and the rest of the scene still fires. As with
    `fire_cell`, every slot that was made sure of has to be registered still with those loops once the scene's fire has been
    sent. One that is not (a tempo change came between, and the engine may have dropped its launch) is made sure of and fired
    again by itself, `FIRE_TRIES` times in all with the scene's fire. The scene is not fired again: that would start the cells
    it did launch from the top once more.

    Raises:
        ValueError: `scene` is outside 0 to 7.
        EngineUnavailable: the engine could not be told, or its sound card is not open.
    """
    _check_scene(scene)
    checked: Registered = {}
    for row in conn.execute("select deck from engine_slots where scene = ? and state = 'ok' order by deck", (scene,)).fetchall():
        try:
            loops = _ensured(conn, engine, row["deck"], scene)
        except DeckLoadError:
            continue  # unregistered and marked failed, and logged: the engine has nothing of it to fire
        if loops is not None:
            checked[(row["deck"], scene)] = loops
    engine.send("fire_scene", scene=scene)
    for (deck, _), loops in checked.items():
        if engine.registered.get((deck, scene)) != loops:
            try:
                _fire(conn, engine, deck, scene, FIRE_TRIES - 1)
            except DeckLoadError:
                continue


def restore_slots(conn: sqlite3.Connection, engine: Engine) -> None:
    """Register every `ok` slot with an engine that has just started, stretching what is missing, then delete the cached loops no slot plays.

    A slot whose loops cannot be made is unregistered and marked failed, and the others carry on, with one exception: a slot
    whose loops are not in the cache and whose source files are not there either (a drive that is not mounted yet) is left `ok`
    and unregistered. It is made the next time it is loaded or fired, when the files are back; `ensure_loops` marks it failed
    if they are still gone then. What is pruned is every `loop-*.wav` in a track's cache folders that no `ok` slot plays at
    the engine's tempo target; slices and decoded files are kept. Nothing is fired.

    Raises:
        EngineUnavailable: the engine could not be told.
    """
    for deck, scene in _ok_cells(conn):
        try:
            _settle(conn, engine, deck, scene, spare_missing=True)
        except DeckLoadError:
            continue  # dealt with and logged where it happened
    with _LOAD_LOCK:  # so that no load is half way: its loops made, its row not yet written
        tempo = _target(engine)
        keep: set[Path] = set()
        for row in conn.execute(_SLOT + " where s.state = 'ok'").fetchall():
            loops = _slot_loops(row, tempo)
            if loops is not None:
                keep.update(path for path in loops[0] if path is not None)
        folders = {folder for track in conn.execute("select path, content_hash, stems_dir from tracks").fetchall() for folder in (cache_dir(track), mix_cache_dir(track))}
        prune_loops(sorted(folders), keep)


def retempo(conn: sqlite3.Connection, engine: Engine, tempo: float, is_current: Callable[[], bool] = lambda: True) -> None:
    """Change the session tempo: stretch every `ok` slot's loops for `tempo` and register them, the cells in use first.

    1. The slots whose cells are playing, then those that are fired (as `engine.latest()` has them), are stretched, while the
       engine plays on at the old tempo.
    2. `engine.retempo` is given every `ok` slot whose loops for `tempo` are good on disk by then, and every slot with no grid
       (it needs no new audio and goes through with the file it has). That is the cells of step 1, and also any cell that was
       loaded or fired meanwhile, whose loops `load_deck` or `ensure_loops` has cut already: the engine forgets every cell it is
       not given here. The engine switches on the next bar line, or at once if nothing is playing.
    3. Every other slot is stretched and registered, one at a time. Before each, the engine is asked again what is in use, and
       a cell that is playing or fired by now is done ahead of the idle ones.

    A slot whose loops cannot be made is unregistered and marked failed, and the others carry on, so every `ok` slot ends
    registered for `tempo`.

    The caller sets the engine's tempo target to `tempo` first (`Engine.set_tempo_target`): that is what a load made meanwhile,
    and `ensure_loops`, cut their loops for.

    Args:
        tempo: The new tempo in BPM.
        is_current: Asked before each slot is stretched, again before the engine or `engine_slots` is touched for it, and just before
            `engine.retempo` is called. Once it says no, a newer call has taken over and will do every slot again: this one
            returns at once, registering nothing more and failing no slot.

    Raises:
        EngineUnavailable: the engine could not be told.
    """
    slots = set(_ok_cells(conn))
    for deck, scene in [cell for cell in _in_use(engine) if cell in slots]:
        if not is_current():
            return
        try:
            _settle(conn, engine, deck, scene, tempo, is_current, register=False)
        except DeckLoadError:
            continue  # it could not be stretched: unregistered and marked failed, so it falls silent now rather than staying fired with nothing to play
    with _LOAD_LOCK:
        if not is_current():
            return
        cells: Registered = {}
        counts: list[tuple[int, int, int]] = []
        for row in conn.execute(_SLOT + " where s.state = 'ok' order by s.deck, s.scene").fetchall():  # as the slots are now
            loops = _slot_loops(row, tempo)
            if loops is not None and (loops[1] is None or _good(row, row["phrase_index"], row["bars"], row["pitch"], tempo, loops)):
                cells[(row["deck"], row["scene"])] = loops
                if _stems(loops) != row["stems_loaded"]:
                    counts.append((_stems(loops), row["deck"], row["scene"]))
        engine.retempo(tempo, cells)
        for count in counts:  # the track's stems arrived since the slot was loaded: the row says what is registered now
            conn.execute("update engine_slots set stems_loaded = ? where deck = ? and scene = ?", count)
    done: set[Cell] = set()
    while is_current():
        left = [cell for cell in _ok_cells(conn) if cell not in done]  # read again each time: a slot loaded since the start is in it
        if not left:
            return
        deck, scene = next((cell for cell in _in_use(engine) if cell in left), left[0])
        done.add((deck, scene))
        try:
            _settle(conn, engine, deck, scene, tempo, is_current)
        except DeckLoadError:
            continue
