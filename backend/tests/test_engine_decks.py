"""Deck loads, pitch, restore and re-tempo on the engine, against `Engine(inprocess=True)`: no sound card and no engine process.

Most tracks here are at the session's own tempo, 128, where a slice is within a few samples of its loop and is trimmed or padded with
no call to the stretcher. Where a test is about order or failure the stretcher is replaced by `stand_in`. Three tests run Rubber Band:
the half-time track and the tempo change, for the length of what comes out, and the shifted track with no grid, which is two seconds long.
"""

import contextlib
import json
import os
import shutil
import sqlite3
import subprocess
import threading
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest
import soundfile as sf

from fableton.db import connect, migrate
from fableton.engine import decks, stretch
from fableton.engine.client import Engine, EngineUnavailable
from fableton.engine.decks import clear_slot, ensure_loops, load_deck, restore_slots, retempo, set_pitch
from fableton.engine.mixer import BLOCK, bar_samples
from fableton.engine.stretch import StretchError
from fableton.library.deckfiles import DeckLoadError
from fableton.library.slices import phrase_slice
from tests.refaudio import make_reference

SR = 44100
BAR = bar_samples(128.0)  # 82688: the engine starts at 128
SLOWER = bar_samples(124.0)  # 85355
STEMS = ("vocals", "drums", "bass", "other")


@pytest.fixture(autouse=True)
def tidy(tmp_path):
    """A loaded deck is about 30 MB of slices and loops: none of it is kept once its test is over."""
    yield
    shutil.rmtree(tmp_path, ignore_errors=True)


@pytest.fixture
def conn(tmp_path):
    c = connect(tmp_path / "db.sqlite")
    migrate(c)
    yield c
    c.close()


@pytest.fixture
def engine():
    e = Engine(inprocess=True)
    yield e
    e.close()


class Refs(NamedTuple):
    """Audio made once for the whole file and copied into each test's library.

    Attributes:
        source: Nine bars of the reference audio at each tempo a test has a track at: enough for an 8-bar phrase (a longer slice is padded).
        first: Its first eight bars, exactly as `phrase_slice` cuts them.
        mp3: Two seconds of a 440 Hz tone.
    """

    source: dict[float, Path]
    first: dict[float, Path]
    mp3: Path


@pytest.fixture(scope="module")
def refs(tmp_path_factory) -> Refs:
    folder = tmp_path_factory.mktemp("ref")
    source = {bpm: make_reference(folder / f"ref-{bpm:g}.wav", bpm=bpm, bars=9)["path"] for bpm in (128.0, 86.0)}
    first = {bpm: phrase_slice(path, folder / f"first-{bpm:g}.wav", 0.0, bpm, 8) for bpm, path in source.items()}
    n = 2 * 48000
    sf.write(folder / "tone.wav", (0.4 * np.sin(2 * np.pi * 440 * np.arange(n) / 48000)).astype(np.float32), 48000, subtype="PCM_16")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(folder / "tone.wav"), str(folder / "tone.mp3")], check=True)
    return Refs(source, first, folder / "tone.mp3")


def add_track(conn, tmp_path: Path, refs: Refs, hash_: str = "h1", stems: bool = True, bpm: float = 128.0, sliced: bool = True) -> int:
    """A track said to be at `bpm`, with a phrase every eight bars and its stems (each a copy of the reference) in `stems/<hash>`.

    Its audio is the reference at that tempo if there is one, else the one at 128: what a track holds does not matter where its
    tempo is only a number to cut and stretch by. With a reference at its tempo, its first phrase is sliced already, as it is
    after an earlier load, so that loading it starts no ffmpeg: that is a fifth of a second a stem on a busy machine.
    `sliced=False` leaves the cutting to the load.
    """
    src = tmp_path / f"{hash_}.wav"
    audio = refs.source.get(bpm, refs.source[128.0])
    shutil.copyfile(audio, src)
    stems_dir = tmp_path / "stems" / hash_
    cache = stems_dir if stems else tmp_path / ".fableton" / hash_
    if stems:
        stems_dir.mkdir(parents=True)
        for name in STEMS:
            shutil.copyfile(audio, stems_dir / f"{name}.wav")
    if sliced and bpm in refs.first:
        cache.mkdir(parents=True, exist_ok=True)
        for name in STEMS if stems else ("mix",):
            shutil.copyfile(refs.first[bpm], cache / f"phrase-0-{name}.wav")
    cur = conn.execute(
        "insert into tracks (content_hash, path, title, bpm, phrase_s, stems_dir, stems_state, analysis_state) values (?, ?, ?, ?, ?, ?, ?, 'ready')",
        (hash_, str(src), hash_, bpm, json.dumps([i * 8 * 240 / bpm for i in range(6)]), str(stems_dir) if stems else None, "ready" if stems else "none"),
    )
    return int(cur.lastrowid)


def add_no_grid(conn, tmp_path: Path, refs: Refs, hash_: str = "ng") -> int:
    """A track with no tempo and no stems: the tone, as an mp3."""
    shutil.copyfile(refs.mp3, tmp_path / f"{hash_}.mp3")
    cur = conn.execute(
        "insert into tracks (content_hash, path, title, bpm, phrase_s, stems_state, analysis_state) values (?, ?, ?, null, '[0.0]', 'none', 'ready')",
        (hash_, str(tmp_path / f"{hash_}.mp3"), hash_),
    )
    return int(cur.lastrowid)


def slot(conn, deck: int, scene: int):
    return conn.execute("select * from engine_slots where deck = ? and scene = ?", (deck, scene)).fetchone()


def loops(folder: Path, bar: int = BAR, pitch: int = 0, phrase: int = 0, bars: int = 8, stems: tuple[str, ...] = STEMS) -> list[Path | None]:
    """The loop files a slot has registered: one for each stem, and None for the rest of the four."""
    tag = "" if bars == 8 else f"-{bars}b"
    paths: list[Path | None] = [folder / f"loop-{phrase}{tag}-{stem}-{bar}-{pitch}.wav" for stem in stems]
    return paths + [None] * (4 - len(paths))


def frames(path: Path) -> int:
    return sf.info(path).frames


class StandIn:
    """In place of the stretcher: a file of the wanted length, written at once.

    Attributes:
        calls: The jobs of every call.
        fail: A call for a cache folder named here raises `StretchError` instead.
        during: If set, called in the middle of every call: something that happens while a slot is being stretched.
        level: The constant level of what is written: silence unless a test wants to tell one stretch from another on a deck's meter.
    """

    def __init__(self, fail=()):
        self.calls: list[list[tuple]] = []
        self.fail = set(fail)
        self.during = None
        self.level = 0.0

    def __call__(self, jobs):
        self.calls.append(list(jobs))
        if self.during is not None:
            self.during()
        if jobs[0][1].parent.name in self.fail:
            raise StretchError(f"Could not stretch {jobs[0][0].name}: simulated")
        for _, dst, n, _, _ in jobs:
            sf.write(dst, np.full((n, 2), self.level, dtype=np.float32), SR, subtype="FLOAT")
        return [job[1] for job in jobs]

    @property
    def folders(self) -> list[str]:
        """The cache folder each call wrote to: which track was stretched, in order."""
        return [jobs[0][1].parent.name for jobs in self.calls]


def stand_in(monkeypatch, fail=()) -> StandIn:
    fake = StandIn(fail)
    monkeypatch.setattr(decks, "stretch_many", fake)
    return fake


def wait_for(check, seconds: float = 10.0) -> bool:
    """Whether `check()` came true within `seconds`."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.002)
    return bool(check())


def spy_on_send(engine: Engine, monkeypatch, before=None) -> list:
    """Keep each command sent to the engine with `send`, as `(op, params)`. `before(sent)` is called ahead of each, with those sent
    so far: for something that gets in between a check and the command that follows it."""
    real, sent = engine.send, []

    def send(op, **params):
        if before is not None:
            before(sent)
        sent.append((op, params))
        return real(op, **params)

    monkeypatch.setattr(engine, "send", send)
    return sent


def play(engine: Engine, deck: int, scene: int = 0) -> None:
    """Fire a cell and render until it sounds: at once if the transport was stopped, else from the next bar line."""
    engine.send("fire", deck=deck, scene=scene)
    engine.pump(BLOCK)
    if engine.latest().decks[deck].playing_scenes != [scene]:
        engine.pump(BAR)
    assert engine.latest().decks[deck].playing_scenes == [scene]


@contextlib.contextmanager
def unreadable(folder: Path):
    """`folder` cannot be looked into while the block runs (what a share that dropped, or a folder without rights, does); its rights come back after."""
    folder.chmod(0)
    try:
        yield
    finally:
        folder.chmod(0o755)


as_root = pytest.mark.skipif(os.geteuid() == 0, reason="chmod 000 denies nothing to root")


# -- loading -------------------------------------------------------------------


def test_load_registers_four_loops_of_the_session_length(conn, engine, tmp_path, refs):
    tid = add_track(conn, tmp_path, refs, sliced=False)
    out = load_deck(conn, engine, deck=2, scene=1, track_id=tid)
    paths, bars = engine.registered[(2, 1)]
    assert bars == 8
    assert paths == [tmp_path / "stems" / "h1" / f"loop-0-{stem}-82688-0.wav" for stem in STEMS]
    for path in paths:
        info = sf.info(path)
        assert (info.frames, info.samplerate, info.channels, info.subtype) == (8 * 82688, SR, 2, "FLOAT")
    assert [frames(tmp_path / "stems" / "h1" / f"phrase-0-{stem}.wav") for stem in STEMS] == [round(8 * 4 * 60 / 128 * SR)] * 4  # made from the same slices the Live backend loads
    row = slot(conn, 2, 1)
    assert (row["track_id"], row["state"], row["phrase_index"], row["stems_loaded"], row["bars"], row["pitch"]) == (tid, "ok", 0, 4, 8, 0)
    assert out == {"deck": 2, "scene": 1, "track_id": tid, "stems_loaded": 4, "pending_stems": False}
    assert conn.execute("select count(*) from jobs").fetchone()[0] == 0
    play(engine, 2, 1)
    assert engine.latest().decks[2].meter > 0.1 and engine.latest().reason is None  # the engine plays what it was given


def test_load_with_phrase_index_cuts_that_phrase(conn, engine, tmp_path, refs):
    tid = add_track(conn, tmp_path, refs)
    load_deck(conn, engine, 0, 0, tid, phrase_index=2)
    folder = tmp_path / "stems" / "h1"
    assert engine.registered[(0, 0)] == (loops(folder, phrase=2), 8)
    assert (folder / "phrase-2-vocals.wav").exists() and frames(folder / "loop-2-vocals-82688-0.wav") == 8 * BAR
    assert slot(conn, 0, 0)["phrase_index"] == 2


def test_half_time_track_registers_sixteen_bars(conn, engine, tmp_path, refs):
    tid = add_track(conn, tmp_path, refs, stems=False, bpm=86.0)  # 8 bars at 86 are nearer 16 bars at 128 than 8; the full mix, so one stretch
    load_deck(conn, engine, 0, 0, tid)
    paths, bars = engine.registered[(0, 0)]
    folder = tmp_path / ".fableton" / "h1"
    assert bars == 16
    assert paths == [folder / "loop-0-mix-82688-0.wav", None, None, None]  # an 8-bar slice: the short name
    assert frames(paths[0]) == 16 * 82688
    assert frames(folder / "phrase-0-mix.wav") == round(8 * 4 * 60 / 86 * SR)
    assert slot(conn, 0, 0)["bars"] == 8  # the slice asked for, not the session bars it landed on
    play(engine, 0)
    assert engine.latest().decks[0].meter > 0.1 and engine.latest().reason is None


def test_sixteen_bar_load_registers_sixteen_bars_and_records_them(conn, engine, tmp_path, refs):
    tid = add_track(conn, tmp_path, refs)
    out = load_deck(conn, engine, 0, 0, tid, bars=16)
    paths, bars = engine.registered[(0, 0)]
    assert bars == 16
    assert [path.name for path in paths] == [f"loop-0-16b-{stem}-82688-0.wav" for stem in STEMS] and all("-16b" in path.name for path in paths)
    assert [frames(path) for path in paths] == [16 * 82688] * 4
    assert slot(conn, 0, 0)["bars"] == 16
    assert out["stems_loaded"] == 4
    assert (tmp_path / "stems" / "h1" / "phrase-0-16b-vocals.wav").exists()


def test_a_load_is_cut_for_the_tempo_that_has_been_asked_for(conn, engine, tmp_path, refs, monkeypatch):
    tid = add_track(conn, tmp_path, refs)
    fake = stand_in(monkeypatch)
    engine.set_tempo_target(124.0)  # the engine is still at 128: its switch waits for the loops
    assert (engine.latest().tempo, engine.bar) == (128.0, SLOWER)
    load_deck(conn, engine, 0, 0, tid)
    assert engine.registered[(0, 0)] == (loops(tmp_path / "stems" / "h1", bar=SLOWER), 8)
    assert [job[2] for job in fake.calls[0]] == [8 * SLOWER] * 4


def test_no_grid_mp3_registers_a_decoded_wav(conn, engine, tmp_path, refs):  # Review Focus 1
    tid = add_no_grid(conn, tmp_path, refs)
    out = load_deck(conn, engine, 0, 0, tid)
    paths, bars = engine.registered[(0, 0)]
    whole = tmp_path / ".fableton" / "ng" / "whole-mix.wav"
    assert str(paths[0]).endswith("whole-mix.wav") and bars is None
    assert paths == [whole, None, None, None]  # never the mp3 itself: the engine reads with soundfile
    info = sf.info(whole)
    assert (info.format, info.samplerate, info.channels) == ("WAV", SR, 2) and abs(info.duration - 2.0) < 0.1
    assert out == {"deck": 0, "scene": 0, "track_id": tid, "stems_loaded": 1, "pending_stems": True}
    row = slot(conn, 0, 0)
    assert (row["state"], row["stems_loaded"]) == ("ok", 1)
    play(engine, 0)
    assert engine.latest().decks[0].meter > 0.1 and engine.latest().reason is None  # the engine could read it


def test_no_grid_track_with_a_pitch_is_shifted_at_its_own_length(conn, engine, tmp_path, refs, monkeypatch):
    tid = add_no_grid(conn, tmp_path, refs)
    seen, real = [], decks.stretch_many
    monkeypatch.setattr(decks, "stretch_many", lambda jobs: (seen.extend(jobs), real(jobs))[1])
    load_deck(conn, engine, 0, 0, tid, pitch=3)
    whole, shifted = tmp_path / ".fableton" / "ng" / "whole-mix.wav", tmp_path / ".fableton" / "ng" / "whole-mix-3.wav"
    assert seen == [(whole, shifted, frames(whole), 3, "mix")]
    assert engine.registered[(0, 0)] == ([shifted, None, None, None], None)
    assert frames(shifted) == frames(whole) and sf.info(shifted).subtype == "FLOAT"
    mono = sf.read(shifted)[0][:, 0]
    heard = np.argmax(np.abs(np.fft.rfft(mono))) * SR / len(mono)
    assert heard == pytest.approx(440 * 2 ** (3 / 12), abs=5)  # three semitones up
    assert slot(conn, 0, 0)["pitch"] == 3

    set_pitch(conn, engine, 0, 0, 0)  # back to the file as it was decoded
    assert engine.registered[(0, 0)] == ([whole, None, None, None], None) and len(seen) == 1
    assert slot(conn, 0, 0)["pitch"] == 0


def test_occupied_slot_is_replaced(conn, engine, tmp_path, refs):
    a = add_track(conn, tmp_path, refs, hash_="ha")
    b = add_track(conn, tmp_path, refs, hash_="hb")
    load_deck(conn, engine, 0, 0, a, phrase_index=1, bars=16, pitch=0)
    play(engine, 0)
    load_deck(conn, engine, 0, 0, b)
    assert engine.registered == {(0, 0): (loops(tmp_path / "stems" / "hb"), 8)}
    rows = conn.execute("select * from engine_slots").fetchall()
    assert [(r["deck"], r["scene"], r["track_id"], r["phrase_index"], r["bars"], r["state"], r["stems_loaded"]) for r in rows] == [(0, 0, b, 0, 8, "ok", 4)]
    engine.pump(2 * BAR)  # the playing cell changes to the new loops on the bar line
    assert engine.latest().decks[0].playing_scenes == [0] and engine.latest().reason is None
    assert loops(tmp_path / "stems" / "ha", phrase=1, bars=16)[0].exists()  # what the slot held stays in the cache


def test_missing_file_raises_with_its_name_and_registers_nothing(conn, engine, tmp_path, refs):
    tid = add_track(conn, tmp_path, refs, hash_="gone")
    (tmp_path / "stems" / "gone" / "drums.wav").unlink()
    with pytest.raises(DeckLoadError, match="drums.wav"):
        load_deck(conn, engine, 0, 0, tid)
    assert engine.registered == {}
    row = slot(conn, 0, 0)
    assert (row["track_id"], row["state"], row["stems_loaded"]) == (tid, "failed", 0)
    assert not list((tmp_path / "stems" / "gone").glob("loop-*"))

    conn.execute("update tracks set missing = 1 where id = ?", (tid,))  # the library has noticed that the track's own file is gone
    with pytest.raises(DeckLoadError, match="gone.wav"):
        load_deck(conn, engine, 1, 0, tid)
    assert engine.registered == {} and slot(conn, 1, 0)["state"] == "failed"

    with pytest.raises(DeckLoadError, match="No track 999"):
        load_deck(conn, engine, 2, 0, 999)
    assert slot(conn, 2, 0) is None  # there is no track to write a slot for


def test_a_load_that_fails_leaves_a_loaded_cell_playing_what_it_had(conn, engine, tmp_path, refs, monkeypatch):
    good = add_track(conn, tmp_path, refs, hash_="good")
    gone = add_track(conn, tmp_path, refs, hash_="gone")
    flagged = add_track(conn, tmp_path, refs, hash_="flagged")
    full = add_track(conn, tmp_path, refs, hash_="full", sliced=False)
    shutil.rmtree(tmp_path / "stems" / "gone")  # its stems are not there
    conn.execute("update tracks set missing = 1 where id = ?", (flagged,))  # the library has noticed that its file is gone
    load_deck(conn, engine, 0, 0, good)
    play(engine, 0)
    was = dict(engine.registered)
    assert was == {(0, 0): (loops(tmp_path / "stems" / "good"), 8)}
    real = decks.prepare_files

    def no_room(track, phrase_index, bars):
        if track["id"] == full:
            raise OSError(28, "No space left on device")  # the disk is full: its slices cannot be cut
        return real(track, phrase_index, bars)

    monkeypatch.setattr(decks, "prepare_files", no_room)
    for track_id, reason in ((gone, "File not found: vocals.wav"), (flagged, "File is missing: flagged.wav"), (full, "No space left on device")):
        with pytest.raises(DeckLoadError, match=reason):
            load_deck(conn, engine, 0, 0, track_id, phrase_index=2, bars=16, pitch=2)
        assert engine.registered == was  # the cell is not touched,
        row = slot(conn, 0, 0)
        assert (row["track_id"], row["phrase_index"], row["bars"], row["pitch"], row["state"], row["stems_loaded"]) == (good, 0, 8, 0, "ok", 4)  # nor is its row
        engine.pump(BAR)
        deck = engine.latest().decks[0]
        assert deck.playing_scenes == [0] and deck.meter > 0.1 and engine.latest().reason is None  # and the deck plays on, what it had
    assert ensure_loops(conn, engine, 0, 0) is True and decks.fire_cell(conn, engine, 0, 0) == 4  # still a slot that can be fired


def test_a_load_that_fails_marks_an_empty_or_a_failed_cell_failed(conn, engine, tmp_path, refs):
    good = add_track(conn, tmp_path, refs, hash_="good")
    gone = add_track(conn, tmp_path, refs, hash_="gone")
    shutil.rmtree(tmp_path / "stems" / "gone")
    with pytest.raises(DeckLoadError, match="vocals.wav"):
        load_deck(conn, engine, 0, 0, gone, phrase_index=1, bars=16, pitch=2)  # onto an empty cell
    row = slot(conn, 0, 0)
    assert (row["track_id"], row["phrase_index"], row["bars"], row["pitch"], row["state"], row["stems_loaded"]) == (gone, 1, 16, 2, "failed", 0)
    assert engine.registered == {}

    conn.execute("insert into engine_slots (deck, scene, track_id, state, stems_loaded) values (1, 0, ?, 'failed', 0)", (good,))  # a cell whose last load failed
    with pytest.raises(DeckLoadError, match="vocals.wav"):
        load_deck(conn, engine, 1, 0, gone, phrase_index=2)
    row = slot(conn, 1, 0)
    assert (row["track_id"], row["phrase_index"], row["state"], row["stems_loaded"]) == (gone, 2, "failed", 0)  # it says what was asked for last, and why it cannot be launched
    assert engine.registered == {}
    with pytest.raises(DeckLoadError, match="Reload"):
        ensure_loops(conn, engine, 1, 0)

    load_deck(conn, engine, 0, 0, good)  # a good load puts a failed cell right
    assert slot(conn, 0, 0)["state"] == "ok" and (0, 0) in engine.registered


def test_stretch_failure_registers_nothing_and_marks_the_slot_failed(conn, engine, tmp_path, refs, monkeypatch):
    tid = add_track(conn, tmp_path, refs)
    real, done = stretch.stretch_loop, []

    def fails_on_the_third_stem(src, dst, n_samples, semitones=0, stem="mix"):
        if stem == "bass":
            raise StretchError(f"Could not stretch {src.name}: simulated")
        done.append(stem)
        return real(src, dst, n_samples, semitones, stem)

    monkeypatch.setattr(stretch, "stretch_loop", fails_on_the_third_stem)
    with pytest.raises(DeckLoadError, match="Could not stretch phrase-0-bass.wav: simulated"):
        load_deck(conn, engine, 0, 0, tid)
    assert sorted(done) == ["drums", "other", "vocals"]  # the others were made, and still nothing is registered
    assert engine.registered == {}
    row = slot(conn, 0, 0)
    assert (row["track_id"], row["state"], row["stems_loaded"]) == (tid, "failed", 0)
    with pytest.raises(DeckLoadError, match="Reload"):
        ensure_loops(conn, engine, 0, 0)


def test_unready_stems_load_the_full_mix_and_enqueue_separate(conn, engine, tmp_path, refs):
    tid = add_track(conn, tmp_path, refs, stems=False)
    out = load_deck(conn, engine, 1, 0, tid)
    folder = tmp_path / ".fableton" / "h1"  # beside the track, until it has a stems folder
    assert engine.registered == {(1, 0): ([folder / "loop-0-mix-82688-0.wav", None, None, None], 8)}  # the full mix as stem 0
    assert frames(folder / "loop-0-mix-82688-0.wav") == 8 * BAR
    assert out == {"deck": 1, "scene": 0, "track_id": tid, "stems_loaded": 1, "pending_stems": True}
    assert conn.execute("select count(*) from jobs where kind = 'separate' and track_id = ?", (tid,)).fetchone()[0] == 1
    assert conn.execute("select stems_state from tracks where id = ?", (tid,)).fetchone()["stems_state"] == "queued"
    assert slot(conn, 1, 0)["stems_loaded"] == 1


def test_a_slot_on_the_full_mix_takes_the_stems_once_they_are_there(conn, engine, tmp_path, refs):
    tid = add_track(conn, tmp_path, refs, stems=False)
    load_deck(conn, engine, 0, 0, tid, pitch=0)
    stems_dir = tmp_path / "stems" / "h1"
    stems_dir.mkdir(parents=True)
    for name in STEMS:
        shutil.copyfile(refs.source[128.0], stems_dir / f"{name}.wav")
    conn.execute("update tracks set stems_state = 'ready', stems_dir = ? where id = ?", (str(stems_dir), tid))  # the separation has finished
    assert ensure_loops(conn, engine, 0, 0) is True
    assert engine.registered[(0, 0)] == (loops(stems_dir), 8)
    assert [frames(path) for path in loops(stems_dir)] == [8 * BAR] * 4
    assert slot(conn, 0, 0)["stems_loaded"] == 4  # the row says what is registered


def test_same_track_on_two_decks(conn, engine, tmp_path, refs):
    tid = add_track(conn, tmp_path, refs)
    load_deck(conn, engine, 0, 0, tid)
    load_deck(conn, engine, 5, 3, tid)
    rows = conn.execute("select deck, scene, track_id, state from engine_slots order by deck").fetchall()
    assert [(r["deck"], r["scene"], r["track_id"], r["state"]) for r in rows] == [(0, 0, tid, "ok"), (5, 3, tid, "ok")]
    assert engine.registered == {(0, 0): (loops(tmp_path / "stems" / "h1"), 8), (5, 3): (loops(tmp_path / "stems" / "h1"), 8)}


def test_concurrent_loads_to_one_slot_are_serialized(conn, engine, tmp_path, refs, monkeypatch):
    a = add_track(conn, tmp_path, refs, hash_="ha")
    b = add_track(conn, tmp_path, refs, hash_="hb")
    real, inside, most, errors = decks.stretch_many, [0], [0], []

    def watched(jobs):
        inside[0] += 1
        most[0] = max(most[0], inside[0])
        time.sleep(0.05)
        try:
            return real(jobs)
        finally:
            inside[0] -= 1

    def go(tid):
        try:
            load_deck(conn, engine, 0, 0, tid)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    monkeypatch.setattr(decks, "stretch_many", watched)
    threads = [threading.Thread(target=go, args=(tid,)) for tid in (a, b)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == [] and most[0] == 1  # one load at a time
    row = slot(conn, 0, 0)
    assert row["state"] == "ok" and row["stems_loaded"] == 4 and row["track_id"] in (a, b)
    winner = "ha" if row["track_id"] == a else "hb"
    assert engine.registered == {(0, 0): (loops(tmp_path / "stems" / winner), 8)}  # the row and the engine name the same track


# -- pitch and clearing --------------------------------------------------------


def test_set_pitch_re_registers_shifted_loops_and_rejects_13(conn, engine, tmp_path, refs, monkeypatch):
    tid = add_track(conn, tmp_path, refs)
    load_deck(conn, engine, 0, 0, tid)
    folder = tmp_path / "stems" / "h1"
    fake = stand_in(monkeypatch)
    set_pitch(conn, engine, 0, 0, 3)
    assert fake.calls == [[(folder / f"phrase-0-{stem}.wav", folder / f"loop-0-{stem}-82688-3.wav", 8 * 82688, 3, stem) for stem in STEMS]]  # all four, together
    assert engine.registered[(0, 0)] == (loops(folder, pitch=3), 8)
    assert slot(conn, 0, 0)["pitch"] == 3
    for semitones in (13, -13):
        with pytest.raises(ValueError, match="-12 and 12"):
            set_pitch(conn, engine, 0, 0, semitones)
    assert slot(conn, 0, 0)["pitch"] == 3 and engine.registered[(0, 0)] == (loops(folder, pitch=3), 8) and len(fake.calls) == 1

    set_pitch(conn, engine, 0, 0, -12)
    assert engine.registered[(0, 0)] == (loops(folder, pitch=-12), 8) and slot(conn, 0, 0)["pitch"] == -12
    set_pitch(conn, engine, 0, 0, 0)  # back: those loops are in the cache, nothing is stretched
    assert engine.registered[(0, 0)] == (loops(folder), 8) and slot(conn, 0, 0)["pitch"] == 0 and len(fake.calls) == 2

    set_pitch(conn, engine, 5, 5, 2)  # an empty slot has nothing to shift
    assert slot(conn, 5, 5) is None and (5, 5) not in engine.registered
    conn.execute("update engine_slots set state = 'failed', stems_loaded = 0")
    set_pitch(conn, engine, 0, 0, 2)  # nor has a failed one
    assert slot(conn, 0, 0)["pitch"] == 0 and len(fake.calls) == 2


def test_a_pitch_that_cannot_be_made_leaves_the_slot_as_it_was(conn, engine, tmp_path, refs, monkeypatch):
    tid = add_track(conn, tmp_path, refs)
    load_deck(conn, engine, 0, 0, tid)
    play(engine, 0)
    stand_in(monkeypatch, fail={"h1"})
    with pytest.raises(DeckLoadError, match="simulated"):
        set_pitch(conn, engine, 0, 0, 3)
    row = slot(conn, 0, 0)
    assert (row["pitch"], row["state"], row["stems_loaded"]) == (0, "ok", 4)
    assert engine.registered == {(0, 0): (loops(tmp_path / "stems" / "h1"), 8)}
    engine.pump(BLOCK)
    assert engine.latest().decks[0].playing_scenes == [0]  # still playing at the pitch it had


def test_load_with_pitch_keeps_it_in_the_slot(conn, engine, tmp_path, refs, monkeypatch):
    tid = add_track(conn, tmp_path, refs)
    fake = stand_in(monkeypatch)
    load_deck(conn, engine, 0, 0, tid, pitch=-2)
    folder = tmp_path / "stems" / "h1"
    assert [(job[3], job[4]) for job in fake.calls[0]] == [(-2, stem) for stem in STEMS]
    assert engine.registered[(0, 0)] == (loops(folder, pitch=-2), 8) and loops(folder, pitch=-2)[0].name == "loop-0-vocals-82688--2.wav"
    assert slot(conn, 0, 0)["pitch"] == -2
    load_deck(conn, engine, 0, 0, tid)  # a load without one sets it back, as on Live
    assert slot(conn, 0, 0)["pitch"] == 0 and engine.registered[(0, 0)] == (loops(folder), 8)
    with pytest.raises(ValueError, match="-12 and 12"):
        load_deck(conn, engine, 1, 0, tid, pitch=13)
    assert slot(conn, 1, 0) is None and (1, 0) not in engine.registered


def test_clear_slot_unregisters_and_deletes_the_row(conn, engine, tmp_path, refs):
    tid = add_track(conn, tmp_path, refs)
    load_deck(conn, engine, 0, 0, tid)
    load_deck(conn, engine, 1, 0, tid)
    play(engine, 0)
    clear_slot(conn, engine, 0, 0)
    assert set(engine.registered) == {(1, 0)}
    assert [(r["deck"], r["scene"]) for r in conn.execute("select deck, scene from engine_slots")] == [(1, 0)]
    engine.pump(BLOCK)
    assert engine.latest().decks[0].playing_scenes == []
    assert all(path.exists() for path in loops(tmp_path / "stems" / "h1"))  # the cache is left for `restore_slots` to prune
    clear_slot(conn, engine, 0, 0)  # an empty slot: nothing to do
    clear_slot(conn, engine, 7, 7)
    assert set(engine.registered) == {(1, 0)}


# -- making sure a slot can be fired ------------------------------------------


def test_ensure_loops_leaves_a_slot_that_is_in_place_alone(conn, engine, tmp_path, refs, monkeypatch):
    tid = add_track(conn, tmp_path, refs)
    load_deck(conn, engine, 0, 0, tid)
    monkeypatch.setattr(decks, "stretch_many", lambda jobs: pytest.fail("stretched again"))
    monkeypatch.setattr(engine, "register", lambda *args: pytest.fail("registered again"))
    assert ensure_loops(conn, engine, 0, 0) is True

    answers: list[bool] = []
    with decks._LOAD_LOCK:  # a load is under way on another deck
        asking = threading.Thread(target=lambda: answers.append(ensure_loops(conn, engine, 0, 0)))
        asking.start()
        asking.join(5.0)
        assert answers == [True]  # a fire does not wait for it


def test_ensure_loops_stretches_after_a_tempo_change(conn, engine, tmp_path, refs):  # Review Focus 2
    tid = add_track(conn, tmp_path, refs)
    load_deck(conn, engine, 0, 0, tid)
    folder = tmp_path / "stems" / "h1"
    engine.set_tempo_target(124.0)
    assert engine.registered[(0, 0)] == (loops(folder), 8)  # still the loops of the old tempo
    assert ensure_loops(conn, engine, 0, 0) is True
    assert SLOWER == 85355
    assert engine.registered[(0, 0)] == (loops(folder, bar=85355), 8)
    assert [frames(path) for path in loops(folder, bar=85355)] == [8 * 85355] * 4
    row = slot(conn, 0, 0)
    assert (row["state"], row["stems_loaded"]) == ("ok", 4)


def test_ensure_loops_rebuilds_a_deleted_cache(conn, engine, tmp_path, refs):  # Review Focus 2
    tid = add_track(conn, tmp_path, refs)
    load_deck(conn, engine, 0, 0, tid)
    folder = tmp_path / "stems" / "h1"
    for path in [*folder.glob("loop-*.wav"), *folder.glob("phrase-*.wav")]:
        path.unlink()  # someone emptied the cache; the stems are still there
    assert ensure_loops(conn, engine, 0, 0) is True
    assert engine.registered[(0, 0)] == (loops(folder), 8)
    assert [frames(path) for path in loops(folder)] == [8 * BAR] * 4
    loops(folder)[2].unlink()  # one loop of the four
    assert ensure_loops(conn, engine, 0, 0) is True
    assert frames(loops(folder)[2]) == 8 * BAR
    assert slot(conn, 0, 0)["state"] == "ok"
    play(engine, 0)
    assert engine.latest().decks[0].meter > 0.1 and engine.latest().reason is None


def test_ensure_loops_false_for_empty_and_raises_for_failed(conn, engine, tmp_path, refs):
    assert ensure_loops(conn, engine, 3, 3) is False
    tid = add_track(conn, tmp_path, refs)
    conn.execute("insert into engine_slots (deck, scene, track_id, state, stems_loaded) values (0, 0, ?, 'failed', 0)", (tid,))
    with pytest.raises(DeckLoadError, match="Reload"):
        ensure_loops(conn, engine, 0, 0)
    assert engine.registered == {} and not list((tmp_path / "stems" / "h1").glob("loop-*"))  # nothing is made for a failed slot


def test_ensure_loops_marks_failed_when_the_source_is_gone(conn, engine, tmp_path, refs):  # Review Focus 2
    gone = add_track(conn, tmp_path, refs, hash_="gone")
    other = add_track(conn, tmp_path, refs, hash_="other")
    load_deck(conn, engine, 0, 0, gone)
    load_deck(conn, engine, 1, 0, other)
    play(engine, 0)
    shutil.rmtree(tmp_path / "stems" / "gone")  # the stems, and with them everything cut from them
    with pytest.raises(DeckLoadError, match="File not found: vocals.wav"):
        ensure_loops(conn, engine, 0, 0)
    row = slot(conn, 0, 0)
    assert (row["state"], row["stems_loaded"]) == ("failed", 0)
    assert engine.registered == {(1, 0): (loops(tmp_path / "stems" / "other"), 8)}
    engine.pump(BLOCK)
    assert engine.latest().decks[0].playing_scenes == [] and engine.latest().decks[0].fired_scenes == []
    with pytest.raises(DeckLoadError, match="Reload"):
        ensure_loops(conn, engine, 0, 0)
    assert ensure_loops(conn, engine, 1, 0) is True and slot(conn, 1, 0)["state"] == "ok"  # the rest of the scene is untouched


def test_ensure_loops_needs_no_source_while_the_loops_are_in_the_cache(conn, engine, tmp_path, refs):
    tid = add_track(conn, tmp_path, refs)
    load_deck(conn, engine, 0, 0, tid)
    folder = tmp_path / "stems" / "h1"
    for name in STEMS:
        (folder / f"{name}.wav").unlink()  # the stems have gone; the loops cut from them have not
    engine.register(0, 0, None, None)  # as after a restart: the engine knows nothing
    assert ensure_loops(conn, engine, 0, 0) is True
    assert engine.registered[(0, 0)] == (loops(folder), 8) and slot(conn, 0, 0)["state"] == "ok"


# -- after a restart -----------------------------------------------------------


def test_restore_slots_registers_every_ok_slot_and_prunes(conn, tmp_path, refs):
    a, b, c, d = (add_track(conn, tmp_path, refs, hash_=name) for name in "abcd")
    folder = {name: tmp_path / "stems" / name for name in "abcd"}
    first = Engine(inprocess=True)
    load_deck(conn, first, 0, 0, a)
    load_deck(conn, first, 1, 2, b, phrase_index=1, bars=16)
    load_deck(conn, first, 2, 0, c)
    load_deck(conn, first, 3, 0, d)
    was = dict(first.registered)
    clear_slot(conn, first, 3, 0)  # its loops stay in the cache
    first.close()
    conn.execute("update engine_slots set state = 'failed', stems_loaded = 0 where deck = 2")
    stale = folder["a"] / "loop-0-vocals-99999-0.wav"  # cut for a tempo nobody is at
    shutil.copyfile(loops(folder["a"])[0], stale)
    loops(folder["a"])[1].unlink()  # and one of the loops in use has gone

    fresh = Engine(inprocess=True)
    try:
        restore_slots(conn, fresh)
        assert fresh.registered == {(0, 0): was[(0, 0)], (1, 2): was[(1, 2)]}
        assert fresh.registered[(1, 2)] == (loops(folder["b"], phrase=1, bars=16), 16)  # a 16-bar slot comes back as 16 bars
        assert [frames(path) for path in loops(folder["a"])] == [8 * BAR] * 4  # the one that had gone was made again
        assert [frames(path) for path in loops(folder["b"], phrase=1, bars=16)] == [16 * BAR] * 4
        assert not stale.exists()
        assert not list(folder["c"].glob("loop-*.wav")) and not list(folder["d"].glob("loop-*.wav"))  # no slot plays these: one failed, one was cleared
        assert len(list(folder["c"].glob("phrase-*.wav"))) == 4 and (folder["c"] / "vocals.wav").exists()  # only loops are pruned
        assert [(r["deck"], r["state"]) for r in conn.execute("select deck, state from engine_slots order by deck")] == [(0, "ok"), (1, "ok"), (2, "failed")]
        assert fresh.latest().is_playing is False  # nothing starts by itself
    finally:
        fresh.close()


def test_restore_slots_fails_a_slot_it_cannot_make_and_carries_on(conn, tmp_path, refs, caplog):
    blocked, fine = (add_track(conn, tmp_path, refs, hash_=name) for name in ("blocked", "fine"))
    first = Engine(inprocess=True)
    load_deck(conn, first, 0, 0, blocked)
    load_deck(conn, first, 1, 0, fine)
    first.close()
    folder = tmp_path / "stems" / "blocked"
    for path in [*folder.glob("loop-*.wav"), *folder.glob("phrase-*.wav")]:
        path.unlink()
    (folder / "phrase-0-vocals.wav").mkdir()  # the cache cannot be written: a folder is in the way of the first slice
    fresh = Engine(inprocess=True)
    try:
        restore_slots(conn, fresh)  # does not raise, whatever kind of error stopped the slot
        assert fresh.registered == {(1, 0): (loops(tmp_path / "stems" / "fine"), 8)}  # the slot after it is still registered
        assert [(r["state"], r["stems_loaded"]) for r in conn.execute("select state, stems_loaded from engine_slots order by deck")] == [("failed", 0), ("ok", 4)]
        assert "phrase-0-vocals.wav" in caplog.text  # the reason is not lost
    finally:
        fresh.close()


def test_restore_slots_leaves_a_slot_whose_files_cannot_be_reached_to_put_itself_right(conn, tmp_path, refs):
    away, lost, here = (add_track(conn, tmp_path, refs, hash_=name) for name in ("away", "lost", "here"))
    first = Engine(inprocess=True)
    load_deck(conn, first, 0, 0, away)
    load_deck(conn, first, 1, 0, lost)
    load_deck(conn, first, 2, 0, here)
    first.close()
    shutil.move(tmp_path / "stems" / "away", tmp_path / "unmounted")  # the drive with its stems, and so its cache, is not there at start
    shutil.rmtree(tmp_path / "stems" / "lost")
    fresh = Engine(inprocess=True)
    try:
        restore_slots(conn, fresh)
        assert fresh.registered == {(2, 0): (loops(tmp_path / "stems" / "here"), 8)}  # not registered: there is nothing to play
        assert [(r["state"], r["stems_loaded"]) for r in conn.execute("select state, stems_loaded from engine_slots order by deck")] == [("ok", 4)] * 3  # and not failed either

        shutil.move(tmp_path / "unmounted", tmp_path / "stems" / "away")  # the drive is back
        assert ensure_loops(conn, fresh, 0, 0) is True  # the next fire finds it
        assert fresh.registered[(0, 0)] == (loops(tmp_path / "stems" / "away"), 8)
        with pytest.raises(DeckLoadError, match="File not found: vocals.wav"):
            ensure_loops(conn, fresh, 1, 0)  # a fire while the files are still gone fails the slot, as at any other time
        assert slot(conn, 1, 0)["state"] == "failed" and (1, 0) not in fresh.registered
    finally:
        fresh.close()


# -- changing tempo ------------------------------------------------------------


def spy_on_retempo(engine: Engine, monkeypatch, log: list) -> None:
    """Note in `log` each time the engine is told to change tempo, and with which cells."""
    real = engine.retempo
    monkeypatch.setattr(engine, "retempo", lambda tempo, cells: (log.append(("engine.retempo", tempo, dict(cells))), real(tempo, cells))[1])


def test_retempo_does_playing_cells_first(conn, engine, tmp_path, refs, monkeypatch):
    for deck, name in enumerate(("rest", "fired", "playing")):
        load_deck(conn, engine, deck, 0, add_track(conn, tmp_path, refs, hash_=name))
    play(engine, 2)
    engine.send("fire", deck=1, scene=0)  # waits for the next bar line
    assert engine.latest().decks[1].fired_scenes == [0] and engine.latest().decks[1].playing_scenes == []
    log: list = []
    fake = stand_in(monkeypatch)
    fake.during = lambda: log.append(("stretch", fake.folders[-1]))
    spy_on_retempo(engine, monkeypatch, log)
    register = engine.register
    monkeypatch.setattr(engine, "register", lambda deck, scene, paths, bars: (log.append(("register", (deck, scene))), register(deck, scene, paths, bars))[1])
    engine.set_tempo_target(124.0)
    retempo(conn, engine, 124.0)
    folder = tmp_path / "stems"
    switched = {(2, 0): (loops(folder / "playing", bar=SLOWER), 8), (1, 0): (loops(folder / "fired", bar=SLOWER), 8)}
    # the cells in use are stretched before the switch and go with it; the rest come after, and nothing is registered twice
    assert log == [("stretch", "playing"), ("stretch", "fired"), ("engine.retempo", 124.0, switched), ("stretch", "rest"), ("register", (0, 0))]
    assert engine.registered == {**switched, (0, 0): (loops(folder / "rest", bar=SLOWER), 8)}
    assert all(job[2] == 8 * SLOWER for jobs in fake.calls for job in jobs)
    engine.pump(2 * BAR)
    state = engine.latest()
    assert state.tempo == 124.0 and state.reason is None
    assert [deck.playing_scenes for deck in state.decks[:3]] == [[], [0], [0]]  # the playing one carried on and the fired one launched
    assert [(r["deck"], r["state"], r["stems_loaded"]) for r in conn.execute("select deck, state, stems_loaded from engine_slots order by deck")] == [(0, "ok", 4), (1, "ok", 4), (2, "ok", 4)]


def test_retempo_with_nothing_playing_switches_at_once(conn, engine, tmp_path, refs, monkeypatch):
    for deck, name in enumerate("ab"):
        load_deck(conn, engine, deck, 0, add_track(conn, tmp_path, refs, hash_=name))
    log: list = []
    fake = stand_in(monkeypatch)
    fake.during = lambda: log.append(("stretch", fake.folders[-1], engine.latest().tempo))
    spy_on_retempo(engine, monkeypatch, log)
    engine.set_tempo_target(124.0)
    retempo(conn, engine, 124.0)
    assert log == [("engine.retempo", 124.0, {}), ("stretch", "a", 124.0), ("stretch", "b", 124.0)]  # the engine was at 124 before any loop was stretched
    assert engine.registered == {(deck, 0): (loops(tmp_path / "stems" / name, bar=SLOWER), 8) for deck, name in enumerate("ab")}
    assert ensure_loops(conn, engine, 0, 0) is True and len(fake.calls) == 2  # in place: nothing more to make


def test_retempo_stops_registering_when_superseded(conn, engine, tmp_path, refs, monkeypatch):
    for deck, name in enumerate("abc"):
        load_deck(conn, engine, deck, 0, add_track(conn, tmp_path, refs, hash_=name))
    current = [True]
    fake = stand_in(monkeypatch)
    fake.during = lambda: current.__setitem__(0, len(fake.calls) < 2)  # a newer tempo is asked for while the second slot is being stretched
    engine.set_tempo_target(124.0)
    retempo(conn, engine, 124.0, is_current=lambda: current[0])
    assert fake.folders == ["a", "b"]  # the third is left to the retempo that took over
    assert engine.registered == {(0, 0): (loops(tmp_path / "stems" / "a", bar=SLOWER), 8)}  # b's loops are for an abandoned tempo: never registered
    assert [r["state"] for r in conn.execute("select state from engine_slots order by deck")] == ["ok", "ok", "ok"]


@pytest.mark.parametrize("during", [1, 2], ids=["the first cell in use", "the last cell in use"])
def test_retempo_superseded_before_the_switch_changes_nothing(conn, engine, tmp_path, refs, monkeypatch, during):
    for deck, name in enumerate("ab"):
        load_deck(conn, engine, deck, 0, add_track(conn, tmp_path, refs, hash_=name))
        play(engine, deck)
    was = dict(engine.registered)
    current = [True]
    fake = stand_in(monkeypatch, fail={"ab"[during - 1]})  # and a stretch that fails for an abandoned tempo fails no slot
    # A newer tempo is asked for while that cell is being stretched. After the last one, the only thing left to stop the engine
    # being told is the check made just before it is.
    fake.during = lambda: current.__setitem__(0, len(fake.calls) < during)
    engine.set_tempo_target(124.0)
    retempo(conn, engine, 124.0, is_current=lambda: current[0])
    assert fake.folders == ["a", "b"][:during]
    assert engine.registered == was and engine.latest().tempo == 128.0
    assert [r["state"] for r in conn.execute("select state from engine_slots order by deck")] == ["ok", "ok"]
    engine.pump(2 * BAR)
    assert engine.latest().tempo == 128.0 and [deck.playing_scenes for deck in engine.latest().decks[:2]] == [[0], [0]]


def test_retempo_superseded_before_it_begins_does_not_tell_the_engine(conn, engine, tmp_path, refs, monkeypatch):
    load_deck(conn, engine, 0, 0, add_track(conn, tmp_path, refs))  # nothing in use: telling the engine is the first thing it would do
    was = dict(engine.registered)
    fake = stand_in(monkeypatch)
    engine.set_tempo_target(124.0)
    retempo(conn, engine, 124.0, is_current=lambda: False)
    assert engine.registered == was and engine.latest().tempo == 128.0 and fake.calls == []


def test_retempo_gives_the_engine_every_cell_whose_loops_are_cut_already(conn, engine, tmp_path, refs, monkeypatch):
    for deck, name in enumerate("abc"):
        load_deck(conn, engine, deck, 0, add_track(conn, tmp_path, refs, hash_=name))
    play(engine, 0)
    at_128 = dict(engine.registered)
    fake = stand_in(monkeypatch)
    engine.set_tempo_target(124.0)
    retempo(conn, engine, 124.0)
    engine.pump(2 * BAR)
    assert engine.latest().tempo == 124.0 and len(fake.calls) == 3

    log: list = []
    spy_on_retempo(engine, monkeypatch, log)
    monkeypatch.setattr(engine, "register", lambda *args: pytest.fail("registered one by one"))
    engine.set_tempo_target(128.0)
    retempo(conn, engine, 128.0)  # and back: every loop for 128 is in the cache
    assert log == [("engine.retempo", 128.0, at_128)]  # so every cell goes with the switch, in use or not, and none is forgotten for a while
    assert engine.registered == at_128 and len(fake.calls) == 3
    engine.pump(2 * SLOWER)
    assert engine.latest().tempo == 128.0 and engine.latest().decks[0].playing_scenes == [0]


def test_a_cell_fired_while_the_cells_in_use_are_stretched_goes_with_the_switch(conn, engine, tmp_path, refs, monkeypatch):
    for deck, name in enumerate(("playing", "idle1", "idle2", "late")):
        load_deck(conn, engine, deck, 0, add_track(conn, tmp_path, refs, hash_=name))
    play(engine, 0)
    log: list = []
    fake = stand_in(monkeypatch)
    spy_on_retempo(engine, monkeypatch, log)
    answers: list[int] = []
    fire_cell = decks.fire_cell
    firing = threading.Thread(target=lambda: answers.append(fire_cell(conn, engine, 3, 0)))

    def fire_while_the_playing_slot_is_stretched():
        if len(fake.calls) == 1:
            firing.start()
            assert wait_for(decks._LOAD_LOCK._gate.locked)  # it has loops of its own to stretch, and is waiting for its turn

    fake.during = fire_while_the_playing_slot_is_stretched
    engine.set_tempo_target(124.0)
    retempo(conn, engine, 124.0)
    firing.join()
    assert answers == [4]
    assert fake.folders == ["playing", "late", "idle1", "idle2"]  # stretched as soon as the slot under way was done
    assert set(log[0][2]) == {(0, 0), (3, 0)}  # and given to the engine with the switch, though it was not in use when the tempo change began
    engine.pump(2 * BAR)
    state = engine.latest()
    assert state.tempo == 124.0 and [deck.playing_scenes for deck in state.decks[:4]] == [[0], [], [], [0]]  # it did not wait for the idle slots: it is playing


def test_retempo_does_a_cell_that_came_into_use_meanwhile_before_the_idle_ones(conn, engine, tmp_path, refs, monkeypatch):
    for deck, name in enumerate(("playing", "idle1", "idle2", "late")):
        load_deck(conn, engine, deck, 0, add_track(conn, tmp_path, refs, hash_=name))
    play(engine, 0)
    log: list = []
    fake = stand_in(monkeypatch)
    spy_on_retempo(engine, monkeypatch, log)

    def fire_while_the_playing_slot_is_stretched():
        if len(fake.calls) == 1:
            engine.send("fire", deck=3, scene=0)  # with the loops it has: too late for the list the tempo change began with

    fake.during = fire_while_the_playing_slot_is_stretched
    engine.set_tempo_target(124.0)
    retempo(conn, engine, 124.0)
    assert set(log[0][2]) == {(0, 0)}  # its loops for the new tempo did not exist when the engine was told
    assert fake.folders == ["playing", "late", "idle1", "idle2"]  # so it is the first to be stretched after that
    engine.pump(2 * BAR)
    state = engine.latest()
    assert state.tempo == 124.0 and [deck.playing_scenes for deck in state.decks[:4]] == [[0], [], [], [0]]


def test_retempo_keeps_a_sixteen_bar_slot_sixteen_bars(conn, engine, tmp_path, refs, monkeypatch):
    tid = add_track(conn, tmp_path, refs)
    load_deck(conn, engine, 0, 0, tid, phrase_index=1, bars=16, pitch=0)
    folder = tmp_path / "stems" / "h1"
    assert engine.registered[(0, 0)] == (loops(folder, phrase=1, bars=16), 16)
    fake = stand_in(monkeypatch)
    engine.set_tempo_target(124.0)
    retempo(conn, engine, 124.0)
    assert engine.registered[(0, 0)] == (loops(folder, bar=SLOWER, phrase=1, bars=16), 16)
    assert all("-16b" in path.name for path in engine.registered[(0, 0)][0])
    assert [frames(path) for path in loops(folder, bar=SLOWER, phrase=1, bars=16)] == [16 * 85355] * 4
    assert [job[0].name for job in fake.calls[0]] == [f"phrase-1-16b-{stem}.wav" for stem in STEMS]  # stretched from the 16-bar slices
    assert slot(conn, 0, 0)["bars"] == 16


def test_retempo_keeps_the_pitch_of_a_slot(conn, engine, tmp_path, refs, monkeypatch):
    tid = add_track(conn, tmp_path, refs)
    fake = stand_in(monkeypatch)
    load_deck(conn, engine, 0, 0, tid, pitch=5)
    engine.set_tempo_target(124.0)
    retempo(conn, engine, 124.0)
    assert engine.registered[(0, 0)] == (loops(tmp_path / "stems" / "h1", bar=SLOWER, pitch=5), 8)
    assert [(job[2], job[3]) for job in fake.calls[-1]] == [(8 * SLOWER, 5)] * 4


def test_retempo_passes_a_no_grid_slot_through_as_it_is(conn, engine, tmp_path, refs, monkeypatch):
    load_deck(conn, engine, 0, 0, add_no_grid(conn, tmp_path, refs, "playing"))
    load_deck(conn, engine, 1, 0, add_no_grid(conn, tmp_path, refs, "idle"))
    load_deck(conn, engine, 2, 0, add_track(conn, tmp_path, refs, hash_="grid"))
    play(engine, 0)
    was = dict(engine.registered)
    assert was[(0, 0)] == ([tmp_path / ".fableton" / "playing" / "whole-mix.wav", None, None, None], None)
    log: list = []
    fake = stand_in(monkeypatch)
    spy_on_retempo(engine, monkeypatch, log)
    engine.set_tempo_target(124.0)
    retempo(conn, engine, 124.0)
    assert log == [("engine.retempo", 124.0, {(0, 0): was[(0, 0)], (1, 0): was[(1, 0)]})]  # both go with the switch, playing or not: the same file, no bars
    assert fake.folders == ["grid"]  # only the track with a grid needed new audio
    assert engine.registered == {(0, 0): was[(0, 0)], (1, 0): was[(1, 0)], (2, 0): (loops(tmp_path / "stems" / "grid", bar=SLOWER), 8)}
    engine.pump(2 * BAR)
    state = engine.latest()
    assert state.tempo == 124.0 and state.decks[0].playing_scenes == [0] and state.decks[0].meter > 0.1  # still sounding after the switch


def test_retempo_fails_a_slot_it_cannot_stretch_and_unregisters_it(conn, engine, tmp_path, refs, monkeypatch):
    for deck, name in enumerate(("playing", "good", "idle")):
        load_deck(conn, engine, deck, 0, add_track(conn, tmp_path, refs, hash_=name))
    play(engine, 0)
    play(engine, 1)
    fake = stand_in(monkeypatch, fail={"playing", "idle"})
    engine.set_tempo_target(124.0)
    retempo(conn, engine, 124.0)  # does not raise: the others carry on
    assert fake.folders == ["playing", "good", "idle"]
    assert engine.registered == {(1, 0): (loops(tmp_path / "stems" / "good", bar=SLOWER), 8)}
    assert [(r["state"], r["stems_loaded"]) for r in conn.execute("select state, stems_loaded from engine_slots order by deck")] == [("failed", 0), ("ok", 4), ("failed", 0)]
    engine.pump(2 * BAR)
    state = engine.latest()
    assert state.tempo == 124.0
    assert [(deck.playing_scenes, deck.fired_scenes) for deck in state.decks[:3]] == [([], []), ([0], []), ([], [])]  # the failed one is not left fired for good
    with pytest.raises(DeckLoadError, match="Reload"):
        ensure_loops(conn, engine, 0, 0)


# -- a cache that is out of date ----------------------------------------------


@pytest.mark.parametrize("repair", ["ensure_loops", "load_deck"])
@pytest.mark.parametrize(
    ("was", "now", "session_was", "session_now"),
    [(86.0, 172.0, 16, 8), (126.0, 128.0, 8, 8)],
    ids=["analysed at half its tempo", "analysed two beats a minute out"],
)
def test_a_track_whose_tempo_is_put_right_is_cut_and_stretched_again(conn, engine, tmp_path, refs, monkeypatch, repair, was, now, session_was, session_now):
    tid = add_track(conn, tmp_path, refs, stems=False, bpm=was, sliced=False)  # the full mix: one slice to cut each time, not four
    folder = tmp_path / ".fableton" / "h1"
    piece, loop = folder / "phrase-0-mix.wav", folder / "loop-0-mix-82688-0.wav"
    fake = stand_in(monkeypatch)
    fake.level = 0.1
    load_deck(conn, engine, 0, 0, tid)
    assert engine.registered[(0, 0)] == ([loop, None, None, None], session_was)
    assert (frames(piece), frames(loop)) == (round(8 * 4 * 60 / was * SR), session_was * BAR)
    play(engine, 0)
    assert engine.latest().decks[0].meter == pytest.approx(0.1, abs=0.01)
    sent = spy_on_send(engine, monkeypatch)

    conn.execute("update tracks set bpm = ? where id = ?", (now, tid))  # analysed again; the slice and the loop in the cache are for the old tempo
    fake.level = 0.2
    if repair == "ensure_loops":
        assert ensure_loops(conn, engine, 0, 0) is True
    else:
        load_deck(conn, engine, 0, 0, tid)
    assert frames(piece) == round(8 * 4 * 60 / now * SR)  # cut again at the tempo it has now
    assert frames(loop) == session_now * BAR
    assert [[job[:3] for job in jobs] for jobs in fake.calls[1:]] == [[(piece, loop, session_now * BAR)]]  # and stretched again, from the new slice
    assert engine.registered[(0, 0)] == ([loop, None, None, None], session_now)
    row = slot(conn, 0, 0)
    assert (row["state"], row["stems_loaded"]) == ("ok", 1)
    engine.pump(BAR)  # past the bar line: the cell, playing all along, changes to its new loop there
    engine.pump(BLOCK)
    state = engine.latest()
    assert state.reason is None and state.decks[0].playing_scenes == [0] and sent == []  # still playing, and never fired again
    assert state.decks[0].meter == pytest.approx(0.2, abs=0.01)  # and what it plays is the new loop: the engine has read the file again
    assert ensure_loops(conn, engine, 0, 0) is True and len(fake.calls) == 2  # in place now


def test_a_loop_that_is_the_wrong_length_or_older_than_its_slice_is_made_again(conn, engine, tmp_path, refs, monkeypatch):
    tid = add_track(conn, tmp_path, refs)
    load_deck(conn, engine, 0, 0, tid)
    folder = tmp_path / "stems" / "h1"
    vocals, drums, bass, other = loops(folder)
    fake = stand_in(monkeypatch)
    sf.write(vocals, np.zeros((1000, 2), dtype=np.float32), SR, subtype="FLOAT")  # cut short
    os.utime(folder / "phrase-0-drums.wav")  # its slice has been cut again since
    bass.write_bytes(b"not audio")
    assert ensure_loops(conn, engine, 0, 0) is True
    assert [[job[4] for job in jobs] for jobs in fake.calls] == [["vocals", "drums", "bass"]]  # the one that was good is left alone
    assert [frames(path) for path in (vocals, drums, bass, other)] == [8 * BAR] * 4
    assert ensure_loops(conn, engine, 0, 0) is True and len(fake.calls) == 1

    ahead = time.time() + 3600
    os.utime(folder / "phrase-0-vocals.wav", (ahead, ahead))  # a slice dated in the future, by a clock that was set back since
    assert ensure_loops(conn, engine, 0, 0) is True
    assert [[job[4] for job in jobs] for jobs in fake.calls[1:]] == [["vocals"]]
    assert ensure_loops(conn, engine, 0, 0) is True and len(fake.calls) == 2  # made once more, not at every look from now on

    (folder / "phrase-0-other.wav").unlink()  # a loop whose slice has gone is judged by its length alone
    for name in STEMS:
        (folder / f"{name}.wav").unlink()
    assert ensure_loops(conn, engine, 0, 0) is True and len(fake.calls) == 2


def spy_on_register(engine: Engine, monkeypatch) -> list:
    """Keep each cell the engine is given, as `(deck, scene, "loops")`, or `(deck, scene, None)` when it is told to forget it."""
    real, log = engine.register, []
    monkeypatch.setattr(engine, "register", lambda deck, scene, paths, bars: (log.append((deck, scene, None if paths is None else "loops")), real(deck, scene, paths, bars))[1])
    return log


def two_decks_playing_one_track(conn, engine, tmp_path, refs, fake: StandIn) -> None:
    tid = add_track(conn, tmp_path, refs)
    fake.level = 0.1
    load_deck(conn, engine, 0, 0, tid)
    load_deck(conn, engine, 1, 0, tid)
    engine.send("fire_scene", scene=0)
    engine.pump(BLOCK)
    assert [deck.meter for deck in engine.latest().decks[:2]] == pytest.approx([0.4, 0.4], abs=0.01)  # four stems at 0.1 on each
    fake.level = 0.2  # what is stretched from here on can be told from that


def test_loops_made_again_under_their_names_are_read_again_and_the_decks_play_on(conn, engine, tmp_path, refs, monkeypatch):
    fake = stand_in(monkeypatch)
    two_decks_playing_one_track(conn, engine, tmp_path, refs, fake)
    was = dict(engine.registered)
    log = spy_on_register(engine, monkeypatch)
    sent = spy_on_send(engine, monkeypatch)
    for stem in STEMS:
        os.utime(tmp_path / "stems" / "h1" / f"phrase-0-{stem}.wav")  # the slices have been cut again since: the loops are out of date
    assert ensure_loops(conn, engine, 0, 0) is True
    # Each cell that has these files is given them again, under the same names, which makes the engine read them again. Neither is told to forget them.
    assert sorted(log) == [(0, 0, "loops"), (1, 0, "loops")]
    assert engine.registered == was and len(fake.calls) == 2
    engine.pump(BLOCK)
    state = engine.latest()
    assert [deck.playing_scenes for deck in state.decks[:2]] == [[0], [0]]  # a deck does not go silent because its cache was repaired
    assert [deck.meter for deck in state.decks[:2]] == pytest.approx([0.4, 0.4], abs=0.01)  # what it had, up to the bar line
    engine.pump(BAR)
    engine.pump(BLOCK)
    state = engine.latest()
    assert [deck.playing_scenes for deck in state.decks[:2]] == [[0], [0]] and state.reason is None
    assert [deck.meter for deck in state.decks[:2]] == pytest.approx([0.8, 0.8], abs=0.01)  # past it, what is on disk now, on both decks
    assert sent == []  # and nobody had to fire them again


def test_loops_made_because_they_had_gone_leave_a_playing_cell_playing(conn, engine, tmp_path, refs, monkeypatch):
    fake = stand_in(monkeypatch)
    two_decks_playing_one_track(conn, engine, tmp_path, refs, fake)
    log = spy_on_register(engine, monkeypatch)
    for path in loops(tmp_path / "stems" / "h1"):
        path.unlink()  # someone emptied the cache while the cells were playing
    assert ensure_loops(conn, engine, 0, 0) is True
    assert log == [(0, 0, "loops")]  # nothing was out of date: no cell is made to stop
    engine.pump(BLOCK)
    assert [deck.playing_scenes for deck in engine.latest().decks[:2]] == [[0], [0]]
    assert ensure_loops(conn, engine, 1, 0) is True and len(fake.calls) == 2 and len(log) == 1  # the other deck finds them there


# -- what cannot be written, and what is not a slot ----------------------------


def test_a_cache_folder_that_cannot_be_made_fails_the_load_with_the_reason(conn, engine, tmp_path, refs):
    tid = add_track(conn, tmp_path, refs, stems=False, sliced=False)
    (tmp_path / ".fableton").write_text("in the way")  # where the folder for this track's slices would go
    with pytest.raises(DeckLoadError, match=".fableton"):
        load_deck(conn, engine, 0, 0, tid)
    row = slot(conn, 0, 0)
    assert (row["state"], row["stems_loaded"]) == ("failed", 0) and engine.registered == {}


def test_a_slot_row_that_cannot_be_written_leaves_no_cell_behind(conn, engine, tmp_path, refs):
    tid = add_track(conn, tmp_path, refs)

    class NoSlotWrites:
        """The connection, but with the disk full when a slot is written."""

        def execute(self, sql, *args):
            if sql.startswith("insert into engine_slots"):
                raise sqlite3.OperationalError("database or disk is full")
            return conn.execute(sql, *args)

    with pytest.raises(sqlite3.OperationalError, match="disk is full"):
        load_deck(NoSlotWrites(), engine, 0, 0, tid)
    assert engine.registered == {} and slot(conn, 0, 0) is None  # a cell with no row would be played by a scene fire

    other = add_track(conn, tmp_path, refs, hash_="other")
    load_deck(conn, engine, 0, 0, tid)  # the same failure for a load onto a cell that is loaded and playing
    play(engine, 0)
    was = dict(engine.registered)
    with pytest.raises(sqlite3.OperationalError, match="disk is full"):
        load_deck(NoSlotWrites(), engine, 0, 0, other, phrase_index=1)
    row = slot(conn, 0, 0)
    assert engine.registered == was and (row["track_id"], row["phrase_index"], row["state"]) == (tid, 0, "ok")  # the cell is given back what its row still says
    engine.pump(2 * BAR)
    deck = engine.latest().decks[0]
    assert deck.playing_scenes == [0] and deck.meter > 0.1 and engine.latest().reason is None  # and plays on


def test_what_is_not_a_slot_or_a_length_is_refused_before_anything_is_done(conn, engine, tmp_path, refs, monkeypatch):
    tid = add_track(conn, tmp_path, refs)
    load_deck(conn, engine, 0, 0, tid)
    play(engine, 0)
    was = dict(engine.registered)
    monkeypatch.setattr(decks, "stretch_many", lambda jobs: pytest.fail("stretched"))
    sent = spy_on_send(engine, monkeypatch)
    for bars in (7, 4, 32, 0):
        with pytest.raises(ValueError, match="Bars must be 8 or 16"):
            load_deck(conn, engine, 0, 0, tid, bars=bars)
    for deck, scene, what in ((8, 0, "Deck"), (-1, 0, "Deck"), (0, 8, "Scene"), (0, -1, "Scene")):
        for call in (
            lambda: load_deck(conn, engine, deck, scene, tid),
            lambda: set_pitch(conn, engine, deck, scene, 1),
            lambda: clear_slot(conn, engine, deck, scene),
            lambda: ensure_loops(conn, engine, deck, scene),
            lambda: decks.fire_cell(conn, engine, deck, scene),
            lambda: decks.stop_cell(conn, engine, deck, scene),
        ):
            with pytest.raises(ValueError, match=f"{what} must be between 0 and 7"):
                call()
    for scene in (8, -1):
        with pytest.raises(ValueError, match="Scene must be between 0 and 7"):
            decks.fire_scene(conn, engine, scene)
    assert engine.registered == was and sent == []
    rows = conn.execute("select * from engine_slots").fetchall()
    assert [(r["deck"], r["scene"], r["bars"], r["state"]) for r in rows] == [(0, 0, 8, "ok")]  # the good slot is as it was
    engine.pump(BLOCK)
    assert engine.latest().decks[0].playing_scenes == [0]


# -- firing and stopping -------------------------------------------------------


def test_fire_cell_fires_a_slot_and_says_how_many_stems_it_has(conn, engine, tmp_path, refs, monkeypatch):
    load_deck(conn, engine, 0, 0, add_track(conn, tmp_path, refs, hash_="full"))
    load_deck(conn, engine, 1, 0, add_track(conn, tmp_path, refs, hash_="mix", stems=False))
    failed = add_track(conn, tmp_path, refs, hash_="failed")
    conn.execute("insert into engine_slots (deck, scene, track_id, state, stems_loaded) values (2, 0, ?, 'failed', 0)", (failed,))
    sent = spy_on_send(engine, monkeypatch)
    assert decks.fire_cell(conn, engine, 0, 0) == 4
    assert decks.fire_cell(conn, engine, 1, 0) == 1  # the full mix, while its stems are pending
    assert sent == [("fire", {"deck": 0, "scene": 0}), ("fire", {"deck": 1, "scene": 0})]
    engine.pump(BLOCK)
    assert [deck.playing_scenes for deck in engine.latest().decks[:2]] == [[0], [0]]
    assert decks.fire_cell(conn, engine, 5, 5) == 0  # an empty slot: nothing is sent
    with pytest.raises(DeckLoadError, match="Reload"):
        decks.fire_cell(conn, engine, 2, 0)
    assert len(sent) == 2

    answers: list[int] = []
    with decks._LOAD_LOCK:  # a load is under way on another deck
        firing = threading.Thread(target=lambda: answers.append(decks.fire_cell(conn, engine, 0, 0)))
        firing.start()
        firing.join(5.0)
        assert answers == [4]  # the fire of a slot that is in place does not wait for it


def test_fire_cell_stretches_first_what_a_tempo_change_has_not_reached(conn, engine, tmp_path, refs, monkeypatch):  # Review Focus 2
    load_deck(conn, engine, 0, 0, add_track(conn, tmp_path, refs))
    fake = stand_in(monkeypatch)
    engine.set_tempo_target(124.0)
    engine.retempo(124.0, {})  # the engine has switched, and this slot's turn has not come
    assert decks.fire_cell(conn, engine, 0, 0) == 4
    assert fake.folders == ["h1"] and engine.registered[(0, 0)] == (loops(tmp_path / "stems" / "h1", bar=SLOWER), 8)
    engine.pump(BLOCK)
    assert engine.latest().decks[0].playing_scenes == [0] and engine.latest().reason is None


def test_a_tempo_change_between_the_check_and_the_fire_does_not_lose_the_launch(conn, engine, tmp_path, refs, monkeypatch):
    load_deck(conn, engine, 0, 0, add_track(conn, tmp_path, refs))
    fake = stand_in(monkeypatch)
    retempo_engine = engine.retempo

    def tempo_change_gets_in(sent):
        if not sent:  # after the slot was found in place, before its fire reaches the engine
            engine.set_tempo_target(124.0)
            retempo_engine(124.0, {})  # the engine forgets every cell it is not given, and this one's loops for 124 are not cut yet

    sent = spy_on_send(engine, monkeypatch, before=tempo_change_gets_in)
    assert decks.fire_cell(conn, engine, 0, 0) == 4
    assert [op for op, _ in sent] == ["fire", "fire"]  # the engine dropped the first, having no such cell; the second came after the loops
    assert fake.folders == ["h1"] and engine.registered[(0, 0)] == (loops(tmp_path / "stems" / "h1", bar=SLOWER), 8)
    engine.pump(BLOCK)
    state = engine.latest()
    assert state.tempo == 124.0 and state.decks[0].playing_scenes == [0] and state.reason is None


def test_fire_cell_stops_trying_after_three_goes(conn, engine, tmp_path, refs, monkeypatch, caplog):
    load_deck(conn, engine, 0, 0, add_track(conn, tmp_path, refs))
    register = engine.register
    sent = spy_on_send(engine, monkeypatch, before=lambda sent: register(0, 0, None, None))  # something forgets the cell ahead of every fire
    assert decks.fire_cell(conn, engine, 0, 0) == 4
    assert [op for op, _ in sent] == ["fire"] * 3
    assert "(0, 0)" in caplog.text  # and it says so


def test_stop_cell_stops_a_slot_without_looking_at_its_loops(conn, engine, tmp_path, refs, monkeypatch):
    load_deck(conn, engine, 0, 0, add_track(conn, tmp_path, refs))
    play(engine, 0)
    monkeypatch.setattr(decks, "stretch_many", lambda jobs: pytest.fail("stretched"))
    engine.set_tempo_target(124.0)  # its loops for this tempo are not cut: a stop does not need them
    sent = spy_on_send(engine, monkeypatch)
    assert decks.stop_cell(conn, engine, 0, 0) == 4
    assert decks.stop_cell(conn, engine, 5, 5) == 0  # an empty slot: nothing is sent
    assert sent == [("stop_cell", {"deck": 0, "scene": 0})]
    engine.pump(BAR)
    assert engine.latest().decks[0].playing_scenes == []


def test_fire_scene_fires_the_slots_it_can_and_fails_the_one_whose_source_is_gone(conn, engine, tmp_path, refs, monkeypatch, caplog):  # Review Focus 2
    for deck, name in enumerate(("a", "gone", "c")):
        load_deck(conn, engine, deck, 0, add_track(conn, tmp_path, refs, hash_=name))
    load_deck(conn, engine, 3, 1, add_track(conn, tmp_path, refs, hash_="other-scene"))
    shutil.rmtree(tmp_path / "stems" / "gone")  # its stems, and everything cut from them
    fake = stand_in(monkeypatch)
    engine.set_tempo_target(124.0)
    engine.retempo(124.0, {})  # the engine has switched and no slot has its loops for 124 yet
    sent = spy_on_send(engine, monkeypatch)
    assert decks.fire_scene(conn, engine, 0) is None
    assert sent == [("fire_scene", {"scene": 0})]  # one command, so the cells start on one boundary
    assert fake.folders == ["a", "c"]  # stretched on demand; the other scene's slot is not touched
    assert [(r["deck"], r["state"]) for r in conn.execute("select deck, state from engine_slots order by deck")] == [(0, "ok"), (1, "failed"), (2, "ok"), (3, "ok")]
    assert "vocals.wav" in caplog.text
    engine.pump(BLOCK)
    state = engine.latest()
    assert [deck.playing_scenes for deck in state.decks[:4]] == [[0], [], [0], []] and state.reason is None


def test_a_tempo_change_between_the_checks_and_a_scene_fire_does_not_lose_the_launch(conn, engine, tmp_path, refs, monkeypatch):
    for deck, name in enumerate("ab"):
        load_deck(conn, engine, deck, 0, add_track(conn, tmp_path, refs, hash_=name))
    fake = stand_in(monkeypatch)
    retempo_engine = engine.retempo

    def tempo_change_gets_in(sent):
        if not sent:
            engine.set_tempo_target(124.0)
            retempo_engine(124.0, {})

    sent = spy_on_send(engine, monkeypatch, before=tempo_change_gets_in)
    decks.fire_scene(conn, engine, 0)
    assert sent == [("fire_scene", {"scene": 0}), ("fire", {"deck": 0, "scene": 0}), ("fire", {"deck": 1, "scene": 0})]  # the engine had neither cell when the scene was fired
    assert fake.folders == ["a", "b"]
    engine.pump(BLOCK)
    state = engine.latest()
    assert state.tempo == 124.0 and [deck.playing_scenes for deck in state.decks[:2]] == [[0], [0]]


def test_a_scene_fire_that_missed_one_cell_fires_that_one_again_and_no_other(conn, engine, tmp_path, refs, monkeypatch):
    for deck, name in enumerate("abc"):
        load_deck(conn, engine, deck, 0, add_track(conn, tmp_path, refs, hash_=name))
    retempo_engine = engine.retempo

    def tempo_command_forgets_one(sent):
        if not sent:  # after the three slots were found in place, before the scene's fire reaches the engine
            retempo_engine(128.0, {cell: loops for cell, loops in engine.registered.items() if cell != (2, 0)})

    sent = spy_on_send(engine, monkeypatch, before=tempo_command_forgets_one)
    decks.fire_scene(conn, engine, 0)
    # The two cells the engine still had were launched by the scene's fire, once: another one would start them again from the top.
    assert sent == [("fire_scene", {"scene": 0}), ("fire", {"deck": 2, "scene": 0})]
    assert set(engine.registered) == {(0, 0), (1, 0), (2, 0)}
    engine.pump(BLOCK)
    state = engine.latest()
    assert [deck.playing_scenes for deck in state.decks[:3]] == [[0], [0], [0]] and state.reason is None


# -- taking turns --------------------------------------------------------------


def test_the_lock_is_not_taken_back_ahead_of_a_thread_that_waits_for_it():
    lock, order = decks._FairLock(), []

    def waits():
        with lock:
            order.append("waited")

    waiting = threading.Thread(target=waits)
    with lock:
        waiting.start()
        assert wait_for(lock._gate.locked)  # it is in line
    with lock:  # asked for again at once, as a tempo change does for its next slot
        order.append("asked again")
    waiting.join()
    assert order == ["waited", "asked again"]


def test_a_fire_in_the_middle_of_a_tempo_change_waits_for_one_slot_not_for_all(conn, engine, tmp_path, refs, monkeypatch):
    for deck, name in enumerate("abc"):
        load_deck(conn, engine, deck, 0, add_track(conn, tmp_path, refs, hash_=name))
    fake = stand_in(monkeypatch)
    answers: list[bool] = []
    firing = threading.Thread(target=lambda: answers.append(ensure_loops(conn, engine, 2, 0)))  # what a fire of the last slot does first

    def fire_while_the_first_slot_is_stretched():
        if len(fake.calls) == 1:
            firing.start()
            assert wait_for(decks._LOAD_LOCK._gate.locked)  # it has loops to stretch, and is waiting for its turn

    fake.during = fire_while_the_first_slot_is_stretched
    engine.set_tempo_target(124.0)
    retempo(conn, engine, 124.0)
    firing.join()
    assert answers == [True]
    assert fake.folders == ["a", "c", "b"]  # stretched as soon as the slot under way was done, and not again when the tempo change got to it
    assert engine.registered == {(deck, 0): (loops(tmp_path / "stems" / name, bar=SLOWER), 8) for deck, name in enumerate("abc")}


# -- an engine that cannot be reached ------------------------------------------


def test_an_engine_that_is_down_is_let_through_and_the_slots_stay_as_they_were(conn, engine, tmp_path, refs, monkeypatch):
    a, b, gone = (add_track(conn, tmp_path, refs, hash_=name) for name in ("a", "b", "gone"))
    shutil.rmtree(tmp_path / "stems" / "gone")
    load_deck(conn, engine, 0, 0, a)
    stand_in(monkeypatch)
    engine.set_tempo_target(124.0)
    engine.close()
    for call in (
        lambda: load_deck(conn, engine, 0, 0, b),
        lambda: load_deck(conn, engine, 1, 0, b),
        lambda: load_deck(conn, engine, 1, 0, gone),  # a load that fails onto an empty cell has the cell to empty, and cannot: no row is written for it
        lambda: set_pitch(conn, engine, 0, 0, 2),
        lambda: clear_slot(conn, engine, 0, 0),
        lambda: ensure_loops(conn, engine, 0, 0),
        lambda: retempo(conn, engine, 124.0),
        lambda: restore_slots(conn, engine),
    ):
        with pytest.raises(EngineUnavailable, match="closed"):
            call()
    with pytest.raises(DeckLoadError, match="vocals.wav"):
        load_deck(conn, engine, 0, 0, gone)  # one that fails onto a loaded cell has nothing to tell the engine: it is refused for its own reason
    rows = conn.execute("select * from engine_slots").fetchall()
    assert [(r["deck"], r["scene"], r["track_id"], r["pitch"], r["state"], r["stems_loaded"]) for r in rows] == [(0, 0, a, 0, "ok", 4)]
    assert engine.registered == {(0, 0): (loops(tmp_path / "stems" / "a"), 8)}  # what the engine was last told, and what the row still says


# -- a stems folder that cannot be looked into ----------------------------------


@as_root
def test_restore_slots_registers_the_healthy_slot_when_another_slots_folder_is_unreadable(conn, tmp_path, refs):
    bad, good = (add_track(conn, tmp_path, refs, hash_=name) for name in ("bad", "good"))
    first = Engine(inprocess=True)
    load_deck(conn, first, 0, 0, bad)
    load_deck(conn, first, 1, 0, good)
    first.close()
    fresh = Engine(inprocess=True)
    try:
        with unreadable(tmp_path / "stems" / "bad"):
            restore_slots(conn, fresh)  # does not raise
        assert fresh.registered == {(1, 0): (loops(tmp_path / "stems" / "good"), 8)}
        assert [(r["state"], r["stems_loaded"]) for r in conn.execute("select state, stems_loaded from engine_slots order by deck")] == [("ok", 4)] * 2  # its source cannot be reached: left to put itself right
    finally:
        fresh.close()


@as_root
def test_fire_scene_fires_the_healthy_slot_and_fails_the_one_whose_folder_is_unreadable(conn, engine, tmp_path, refs, caplog):
    for deck, name in enumerate(("bad", "good")):
        load_deck(conn, engine, deck, 0, add_track(conn, tmp_path, refs, hash_=name))
    with unreadable(tmp_path / "stems" / "bad"):
        assert decks.fire_scene(conn, engine, 0) is None  # does not raise
    assert [(r["deck"], r["state"]) for r in conn.execute("select deck, state from engine_slots order by deck")] == [(0, "failed"), (1, "ok")]
    assert (0, 0) not in engine.registered and "marked failed" in caplog.text
    engine.pump(BLOCK)
    assert [deck.playing_scenes for deck in engine.latest().decks[:2]] == [[], [0]]


@as_root
def test_retempo_switches_the_healthy_slot_and_fails_the_one_whose_folder_is_unreadable(conn, engine, tmp_path, refs, monkeypatch):
    for deck, name in enumerate(("bad", "good")):
        load_deck(conn, engine, deck, 0, add_track(conn, tmp_path, refs, hash_=name))
    stand_in(monkeypatch)
    engine.set_tempo_target(124.0)
    with unreadable(tmp_path / "stems" / "bad"):
        retempo(conn, engine, 124.0)  # does not raise
    assert engine.registered == {(1, 0): (loops(tmp_path / "stems" / "good", bar=SLOWER), 8)}
    assert [(r["state"], r["stems_loaded"]) for r in conn.execute("select state, stems_loaded from engine_slots order by deck")] == [("failed", 0), ("ok", 4)]
    engine.pump(2 * BAR)
    assert engine.latest().tempo == 124.0


@as_root
@pytest.mark.parametrize("call", [ensure_loops, decks.fire_cell], ids=["ensure_loops", "fire_cell"])
def test_a_slot_whose_folder_is_unreadable_fails_with_a_reason_not_a_permission_error(conn, engine, tmp_path, refs, call):
    load_deck(conn, engine, 0, 0, add_track(conn, tmp_path, refs, hash_="bad"))
    with unreadable(tmp_path / "stems" / "bad"):
        with pytest.raises(DeckLoadError, match="File not found"):
            call(conn, engine, 0, 0)
    assert slot(conn, 0, 0)["state"] == "failed" and (0, 0) not in engine.registered
