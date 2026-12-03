"""The helpers the Live decks and the engine decks share (`library/deckfiles.py`), and the names `live/decks.py` still offers."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import fableton
from fableton.db import connect, migrate
from fableton.library import deckfiles
from fableton.library.deckfiles import PHRASE_BARS, PITCH_RANGE, DeckLoadError, cache_dir, frame_count, mix_cache_dir, pending_slots, phrase_start, prepare_files, slice_frames, sources

SR = 44100
STEMS = ("vocals", "drums", "bass", "other")


@pytest.fixture
def conn(tmp_path):
    c = connect(tmp_path / "db.sqlite")
    migrate(c)
    yield c
    c.close()


def wav(path: Path, seconds: float = 1.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.zeros((int(SR * seconds), 2), dtype=np.float32), SR, subtype="PCM_16")
    return path


def add_track(conn, tmp_path: Path, hash_: str = "h1", stems: bool = True, bpm: float | None = 128.0):
    """A track of silence, a second long (a slice past its end is padded), with four stems or none. Returns its row."""
    src = wav(tmp_path / f"{hash_}.wav")
    stems_dir = tmp_path / "stems" / hash_
    if stems:
        for name in STEMS:
            wav(stems_dir / f"{name}.wav")
    bar = 240 / (bpm or 128.0)
    cur = conn.execute(
        "insert into tracks (content_hash, path, title, bpm, phrase_s, stems_dir, stems_state, analysis_state) values (?, ?, ?, ?, ?, ?, ?, 'ready')",
        (hash_, str(src), hash_, bpm, json.dumps([i * 8 * bar for i in range(6)]), str(stems_dir) if stems else None, "ready" if stems else "none"),
    )
    return conn.execute("select * from tracks where id = ?", (cur.lastrowid,)).fetchone()


def test_live_decks_still_exports_the_moved_names():
    from fableton.api import control as api_control
    from fableton.api import decks as api_decks
    from fableton.live import decks as live_decks

    assert live_decks.DeckLoadError is deckfiles.DeckLoadError
    assert api_decks.DeckLoadError is deckfiles.DeckLoadError and api_control.DeckLoadError is deckfiles.DeckLoadError  # one class, whoever raises it
    assert live_decks._prepare_files is deckfiles.prepare_files
    assert live_decks._sources is deckfiles.sources
    assert live_decks._phrase_start is deckfiles.phrase_start
    assert live_decks.pending_slots is deckfiles.pending_slots
    assert (live_decks.PHRASE_BARS, live_decks.PITCH_RANGE) == (PHRASE_BARS, PITCH_RANGE) == (8, 12)


def test_prepare_files_cuts_sixteen_bar_slices(conn, tmp_path):
    track = add_track(conn, tmp_path)
    files, pending = prepare_files(track, 0, 16)
    folder = tmp_path / "stems" / "h1"
    assert files == [(i, folder / f"phrase-0-16b-{stem}.wav") for i, stem in enumerate(STEMS)] and pending is False
    for _, path in files:
        info = sf.info(path)
        assert (info.frames, info.samplerate, info.channels) == (round(16 * 4 * 60 / 128 * SR), SR, 2)  # exactly 16 bars at the track's tempo


def test_prepare_files_cuts_eight_bars_of_the_phrase_asked_for_by_default(conn, tmp_path):
    track = add_track(conn, tmp_path)
    files, _ = prepare_files(track, 2)
    assert [path.name for _, path in files] == [f"phrase-2-{stem}.wav" for stem in STEMS]
    assert sf.info(files[0][1]).frames == round(8 * 4 * 60 / 128 * SR)
    files, _ = prepare_files(track, 99)  # past the last phrase: the last one
    assert files[0][1].name == "phrase-5-vocals.wav"


def test_prepare_files_reuses_a_slice_until_its_source_changes(conn, tmp_path):
    track = add_track(conn, tmp_path)
    stem = tmp_path / "stems" / "h1" / "vocals.wav"
    (_, first), *_ = prepare_files(track, 0)[0]
    os.utime(stem, (1.0, 1.0))
    os.utime(first, (5.0, 5.0))  # newer than its stem, and a time no fresh write would leave
    prepare_files(track, 0)
    assert first.stat().st_mtime == 5.0  # still the same file
    os.utime(stem, (9.0, 9.0))  # the stem has changed since its slice was cut
    prepare_files(track, 0)
    assert first.stat().st_mtime > 9.0  # cut again


@pytest.mark.parametrize(("was", "now"), [(126.0, 128.0), (86.0, 172.0)], ids=["two beats a minute out", "half its tempo"])
def test_prepare_files_cuts_a_slice_again_when_it_is_not_the_length_the_tempo_gives(conn, tmp_path, was, now):
    track = add_track(conn, tmp_path, bpm=was)
    files, _ = prepare_files(track, 0)
    assert [sf.info(path).frames for _, path in files] == [round(8 * 4 * 60 / was * SR)] * 4
    conn.execute("update tracks set bpm = ? where id = ?", (now, track["id"]))  # analysed again; the slices are newer than the stems all the same
    again = conn.execute("select * from tracks where id = ?", (track["id"],)).fetchone()
    assert prepare_files(again, 0)[0] == files  # the same names
    assert [sf.info(path).frames for _, path in files] == [round(8 * 4 * 60 / now * SR)] * 4
    stamps = [path.stat().st_mtime_ns for _, path in files]
    prepare_files(again, 0)
    assert [path.stat().st_mtime_ns for _, path in files] == stamps  # and now they are right: left alone


def test_prepare_files_cuts_a_slice_again_when_it_cannot_be_read(conn, tmp_path):
    track = add_track(conn, tmp_path)
    files, _ = prepare_files(track, 0)
    files[2][1].write_bytes(b"cut off by a crash")
    prepare_files(track, 0)
    assert [sf.info(path).frames for _, path in files] == [661500] * 4


def test_slice_frames_and_frame_count(tmp_path):
    assert (slice_frames(128.0, 8), slice_frames(126.0, 8), slice_frames(172.0, 8), slice_frames(128.0, 16)) == (661500, 672000, 492279, 1323000)
    path = wav(tmp_path / "a.wav", seconds=0.5)
    assert frame_count(path) == 22050 and deckfiles.frames_and_date(path) == (22050, path.stat().st_mtime_ns)
    sf.write(path, np.zeros((100, 2), dtype=np.float32), SR, subtype="PCM_16")  # written again: counted again
    assert frame_count(path) == 100
    assert frame_count(tmp_path / "gone.wav") is None
    (tmp_path / "junk.wav").write_bytes(b"not audio")
    assert frame_count(tmp_path / "junk.wav") is None
    assert frame_count(tmp_path) is None  # a folder


def test_prepare_files_names_a_missing_file(conn, tmp_path):
    track = add_track(conn, tmp_path)
    (tmp_path / "stems" / "h1" / "drums.wav").unlink()
    with pytest.raises(DeckLoadError, match="drums.wav"):
        prepare_files(track, 0)
    assert not list((tmp_path / "stems" / "h1").glob("phrase-*"))  # nothing was cut


def test_prepare_files_turns_a_slice_that_cannot_be_cut_into_a_load_error(conn, tmp_path):
    track = add_track(conn, tmp_path)
    with pytest.raises(DeckLoadError, match="power of two"):
        prepare_files(track, 0, 7)


def test_a_track_with_no_tempo_is_not_sliced(conn, tmp_path):
    for hash_, bpm in (("none", None), ("zero", 0.0)):
        track = add_track(conn, tmp_path, hash_=hash_, stems=False, bpm=bpm)
        assert prepare_files(track, 0) == ([(0, tmp_path / f"{hash_}.wav")], True)  # the file itself: no grid to cut on
        assert not (tmp_path / ".fableton").exists()


def test_sources_are_the_four_stems_when_ready_and_the_full_mix_until_then(conn, tmp_path):
    ready = add_track(conn, tmp_path, hash_="a")
    assert sources(ready) == ([(i, stem, tmp_path / "stems" / "a" / f"{stem}.wav") for i, stem in enumerate(STEMS)], False)
    waiting = add_track(conn, tmp_path, hash_="b", stems=False)
    assert sources(waiting) == ([(0, "mix", tmp_path / "b.wav")], True)
    conn.execute("update tracks set stems_state = 'running' where id = ?", (ready["id"],))  # being separated again: not ready
    again = conn.execute("select * from tracks where id = ?", (ready["id"],)).fetchone()
    assert sources(again) == ([(0, "mix", tmp_path / "a.wav")], True)


def test_phrase_start_holds_the_index_to_the_phrases_there_are(conn, tmp_path):
    track = add_track(conn, tmp_path)  # phrases every 15 s at 128
    assert phrase_start(track, 0) == (0.0, 0)
    assert phrase_start(track, 2) == (30.0, 2)
    assert phrase_start(track, 99) == (75.0, 5)
    assert phrase_start(track, -3) == (0.0, 0)
    conn.execute("update tracks set phrase_s = null where id = ?", (track["id"],))
    assert phrase_start(conn.execute("select * from tracks where id = ?", (track["id"],)).fetchone(), 4) == (0.0, 0)  # no phrases found: the start


def test_slices_are_kept_with_the_stems_or_beside_the_track(conn, tmp_path):
    ready = add_track(conn, tmp_path, hash_="a")
    waiting = add_track(conn, tmp_path, hash_="b", stems=False)
    assert cache_dir(ready) == tmp_path / "stems" / "a" and mix_cache_dir(ready) == tmp_path / ".fableton" / "a"
    assert cache_dir(waiting) == mix_cache_dir(waiting) == tmp_path / ".fableton" / "b"
    files, pending = prepare_files(waiting, 1)
    assert files == [(0, tmp_path / ".fableton" / "b" / "phrase-1-mix.wav")] and pending is True


def test_slots_have_bars_and_start_at_eight(conn, tmp_path):
    track = add_track(conn, tmp_path)
    conn.execute("insert into slots (deck, scene, track_id) values (0, 0, ?)", (track["id"],))  # as the Live path writes a slot: without bars
    assert conn.execute("select bars from slots").fetchone()["bars"] == 8
    conn.execute("update slots set bars = 16")
    assert conn.execute("select bars from slots").fetchone()["bars"] == 16


def test_pending_slots_lists_ok_slots_short_of_four_stems(conn, tmp_path):
    track = add_track(conn, tmp_path, hash_="a", stems=False)
    other = add_track(conn, tmp_path, hash_="b", stems=False)
    rows = [
        (0, 0, track["id"], 2, 16, -3, "ok", 1),  # waiting for its stems
        (1, 0, track["id"], 0, 8, 0, "ok", 4),  # has them
        (2, 0, track["id"], 0, 8, 0, "failed", 0),  # failed: reloaded by hand
        (3, 0, other["id"], 0, 8, 0, "ok", 1),  # another track
    ]
    conn.executemany("insert into slots (deck, scene, track_id, phrase_index, bars, pitch, state, stems_loaded) values (?, ?, ?, ?, ?, ?, ?, ?)", rows)
    found = pending_slots(conn, track["id"])
    assert [(row["deck"], row["scene"], row["phrase_index"], row["bars"], row["pitch"]) for row in found] == [(0, 0, 2, 16, -3)]


def test_engine_and_live_do_not_import_each_other():
    root = Path(fableton.__file__).parent
    for package, other in (("engine", "fableton.live"), ("live", "fableton.engine"), ("library/deckfiles.py", "fableton.engine"), ("library/deckfiles.py", "fableton.live")):
        target = root / package
        for file in [target] if target.is_file() else sorted(target.rglob("*.py")):
            assert other not in file.read_text(), f"{file.relative_to(root)} mentions {other}"
