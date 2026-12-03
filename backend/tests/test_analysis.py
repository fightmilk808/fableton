from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from fableton.db import connect, migrate
from fableton.library.analysis import analyze_file, peaks_of, run_analyze_job
from tests.refaudio import SR, make_reference


@pytest.fixture(scope="module")
def refs(tmp_path_factory) -> dict:
    d = tmp_path_factory.mktemp("refs")
    return {
        "steady128": make_reference(d / "steady128.wav", bpm=128, tonic=0, mode="major", bars=16),
        "intro124": make_reference(d / "intro124.wav", bpm=124, tonic=9, mode="minor", bars=16, intro_beats=8),
        "half140": make_reference(d / "half140.wav", bpm=140, tonic=7, mode="major", bars=16),
        "mono": make_reference(d / "mono.wav", bpm=128, tonic=0, mode="major", bars=8, stereo=False),
    }


def test_steady_128_bpm_loop_detected_within_1_bpm(refs):
    r = analyze_file(refs["steady128"]["path"])
    assert r.bpm is not None and abs(r.bpm - 128) < 1


def test_124_with_intro_first_downbeat_after_intro(refs):
    r = analyze_file(refs["intro124"]["path"])
    assert r.bpm is not None and abs(r.bpm - 124) < 1
    assert r.first_downbeat_s is not None
    assert abs(r.first_downbeat_s - refs["intro124"]["music_start_s"]) < 0.06


def test_half_time_140_reports_folded_candidate(refs):
    r = analyze_file(refs["half140"]["path"])
    assert r.bpm is not None
    assert any(abs(c - 140) < 1 for c in r.bpm_candidates)
    assert abs(r.bpm - 140) < 1 or abs(r.bpm - 70) < 0.5


def test_key_c_major_gives_8B(refs):
    r = analyze_file(refs["steady128"]["path"])
    assert r.camelot == "8B" and r.key_name == "C major"


def test_a_minor_gives_8A(refs):
    r = analyze_file(refs["intro124"]["path"])
    assert r.camelot == "8A" and r.key_name == "A minor"


def test_phrases_every_8_bars_from_first_downbeat(refs):
    r = analyze_file(refs["steady128"]["path"])
    bar = 60 / 128 * 4
    assert len(r.phrases_s) >= 2
    assert abs(r.phrases_s[1] - r.phrases_s[0] - 8 * bar) < 0.1


def test_silent_file_returns_nulls_with_note(tmp_path):
    p = tmp_path / "silent.wav"
    sf.write(p, np.zeros((SR * 5, 2)), SR)
    r = analyze_file(p)
    assert r.bpm is None and r.camelot is None
    assert r.note


def test_sub_second_file_returns_nulls_with_note(tmp_path):
    p = tmp_path / "short.wav"
    sf.write(p, np.random.default_rng(1).normal(0, 0.1, (SR // 4, 2)), SR)
    r = analyze_file(p)
    assert r.bpm is None
    assert r.note


def test_mono_file_ok(refs):
    r = analyze_file(refs["mono"]["path"])
    assert r.bpm is not None and abs(r.bpm - 128) < 1


def test_peaks_length_is_2048_floats(refs):
    r = analyze_file(refs["mono"]["path"])
    assert len(r.peaks) == 2048 * 4
    arr = np.frombuffer(r.peaks, dtype=np.float32)
    assert 0 < arr.max() <= 1.0
    assert len(peaks_of(np.zeros(10), buckets=16)) == 16 * 4


def test_run_analyze_job_writes_row_and_peaks(refs, tmp_path):
    conn = connect(tmp_path / "db.sqlite")
    migrate(conn)
    path = refs["steady128"]["path"]
    conn.execute("insert into tracks (content_hash, path, title) values ('abc', ?, 'Ref')", (str(path),))
    run_analyze_job(conn, 1, peaks_dir=tmp_path / "peaks")
    row = conn.execute("select * from tracks where id = 1").fetchone()
    assert row["analysis_state"] == "ready"
    assert abs(row["bpm"] - 128) < 1
    assert row["camelot"] == "8B"
    assert Path(row["peaks_path"]).exists()
    assert row["phrase_s"].startswith("[")


def test_run_analyze_job_missing_file_marks_failed(tmp_path):
    conn = connect(tmp_path / "db.sqlite")
    migrate(conn)
    conn.execute("insert into tracks (content_hash, path, title) values ('abc', '/nope/x.wav', 'Gone')")
    run_analyze_job(conn, 1, peaks_dir=tmp_path / "peaks")
    row = conn.execute("select analysis_state, error from tracks where id = 1").fetchone()
    assert row["analysis_state"] == "failed"
    assert "x.wav" in row["error"]
