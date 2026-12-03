import subprocess
from pathlib import Path

import pytest

from fableton.db import connect, migrate
from fableton.library.separate import MAX_SEPARATE_S, STEM_FILES, build_command, run_separate_job


@pytest.fixture
def conn(tmp_path: Path):
    c = connect(tmp_path / "db.sqlite")
    migrate(c)
    src = tmp_path / "song.wav"
    src.write_bytes(b"RIFF....WAVE")
    c.execute("insert into tracks (content_hash, path, title, duration_s) values ('h1', ?, 'Song', 200)", (str(src),))
    yield c
    c.close()


def fake_runner_ok(cmd, **kw):
    """Pretend demucs wrote four stems where the command said."""
    out_dir = Path(cmd[cmd.index("-o") + 1])
    src = Path(cmd[-1])
    target = out_dir / "htdemucs_ft" / src.stem
    target.mkdir(parents=True)
    for name in STEM_FILES:
        (target / name).write_bytes(b"wav")
    return subprocess.CompletedProcess(cmd, 0, "", "")


def test_command_contains_model_and_device(tmp_path):
    cmd = build_command(tmp_path / "a.wav", tmp_path / "out")
    assert cmd[:3] == ["python", "-m", "demucs"] or cmd[1:3] == ["-m", "demucs"]
    assert "-n" in cmd and cmd[cmd.index("-n") + 1] == "htdemucs_ft"
    assert "-d" in cmd and cmd[cmd.index("-d") + 1] == "mps"
    assert cmd[-1] == str(tmp_path / "a.wav")
    assert "--two-stems" not in cmd


def test_success_moves_four_files_and_marks_ready(conn, tmp_path):
    stems_dir = tmp_path / "stems"
    run_separate_job(conn, 1, stems_dir=stems_dir, runner=fake_runner_ok)
    row = conn.execute("select stems_state, stems_dir, error from tracks where id = 1").fetchone()
    assert row["stems_state"] == "ready"
    assert row["stems_dir"] == str(stems_dir / "h1")
    assert sorted(p.name for p in (stems_dir / "h1").iterdir()) == sorted(STEM_FILES)
    assert row["error"] is None


def test_nonzero_exit_marks_failed_with_stderr_tail(conn, tmp_path):
    def runner(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1, "", "x" * 2000 + "\nRuntimeError: MPS out of memory")

    run_separate_job(conn, 1, stems_dir=tmp_path / "stems", runner=runner)
    row = conn.execute("select stems_state, error from tracks where id = 1").fetchone()
    assert row["stems_state"] == "failed"
    assert "MPS out of memory" in row["error"]
    assert len(row["error"]) <= 600


def test_missing_output_marks_failed(conn, tmp_path):
    def runner(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 0, "", "")

    run_separate_job(conn, 1, stems_dir=tmp_path / "stems", runner=runner)
    row = conn.execute("select stems_state, error from tracks where id = 1").fetchone()
    assert row["stems_state"] == "failed"
    assert "vocals.wav" in row["error"]


def test_over_20_minutes_skipped_with_message(conn, tmp_path):
    conn.execute("update tracks set duration_s = ? where id = 1", (MAX_SEPARATE_S + 1,))
    called = []

    def runner(cmd, **kw):
        called.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    run_separate_job(conn, 1, stems_dir=tmp_path / "stems", runner=runner)
    row = conn.execute("select stems_state, error from tracks where id = 1").fetchone()
    assert row["stems_state"] == "failed"
    assert row["error"] == "Over 20 minutes, not separated"
    assert called == []


def test_missing_source_file_marks_failed(conn, tmp_path):
    conn.execute("update tracks set path = '/nope/gone.wav' where id = 1")
    run_separate_job(conn, 1, stems_dir=tmp_path / "stems", runner=fake_runner_ok)
    row = conn.execute("select stems_state, error from tracks where id = 1").fetchone()
    assert row["stems_state"] == "failed" and "gone.wav" in row["error"]
