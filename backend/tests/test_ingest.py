import subprocess
from pathlib import Path

import pytest

from fableton.db import connect, migrate
from fableton.jobs import enqueue
from fableton.library.ingest import classify_url, download_command, import_from_live, run_download_job
from fableton.live.client import LiveClient
from tests.fakelive import FakeLive
from tests.test_scan import make_wav


def test_spotify_url_uses_spotdl_list_args(tmp_path):
    cmd = download_command("https://open.spotify.com/track/abc123", tmp_path)
    assert cmd[0] == "spotdl"
    assert "https://open.spotify.com/track/abc123" in cmd
    assert isinstance(cmd, list)
    assert classify_url("https://open.spotify.com/playlist/xyz") == "spotify"


def test_youtube_url_uses_ytdlp_audio_m4a(tmp_path):
    cmd = download_command("https://www.youtube.com/watch?v=dQw4w9WgXcQ", tmp_path)
    assert cmd[0] == "yt-dlp"
    assert "-x" in cmd and cmd[cmd.index("--audio-format") + 1] == "m4a"
    assert cmd[-1] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    assert classify_url("https://soundcloud.com/x/y") == "other"


def test_url_with_shell_metacharacters_passes_as_single_arg(tmp_path):
    evil = "https://example.com/a?b=1;rm -rf / && echo $(whoami)"
    cmd = download_command(evil, tmp_path)
    assert cmd[-1] == evil
    assert all(isinstance(part, str) for part in cmd)


@pytest.fixture
def conn(tmp_path):
    c = connect(tmp_path / "db.sqlite")
    migrate(c)
    yield c
    c.close()


def test_download_success_scans_and_enqueues(conn, tmp_path):
    downloads = tmp_path / "downloads"

    def runner(cmd, **kw):
        make_wav(downloads / "New Song.wav", title="New Song", artist="Who")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    jid = enqueue(conn, "download", payload={"url": "https://open.spotify.com/track/abc"})
    conn.execute("update jobs set state = 'running' where id = ?", (jid,))
    job = dict(conn.execute("select * from jobs where id = ?", (jid,)).fetchone())
    job["payload"] = {"url": "https://open.spotify.com/track/abc"}
    run_download_job(conn, job, downloads_dir=downloads, runner=runner)
    row = conn.execute("select title, source, source_ref from tracks").fetchone()
    assert row["title"] == "New Song" and row["source"] == "link" and row["source_ref"] == "https://open.spotify.com/track/abc"
    kinds = sorted(r["kind"] for r in conn.execute("select kind from jobs where state = 'queued'"))
    assert kinds == ["analyze", "separate"]


def test_download_failure_raises_with_tool_output(conn, tmp_path):
    def runner(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1, "", "ERROR: no match found")

    job = {"id": 1, "kind": "download", "payload": {"url": "https://open.spotify.com/track/abc"}}
    with pytest.raises(RuntimeError, match="no match found"):
        run_download_job(conn, job, downloads_dir=tmp_path / "dl", runner=runner)


def test_download_tool_missing_gives_clear_message(conn, tmp_path):
    def runner(cmd, **kw):
        raise FileNotFoundError(cmd[0])

    job = {"id": 1, "kind": "download", "payload": {"url": "https://youtube.com/watch?v=1"}}
    with pytest.raises(RuntimeError, match="yt-dlp is not installed"):
        run_download_job(conn, job, downloads_dir=tmp_path / "dl", runner=runner)


def test_import_from_live_collects_distinct_audio_paths():
    fake = FakeLive()
    snapshot = {
        "track_count": 3,
        "tracks": [
            {"index": 0, "name": "Mix", "type": "audio", "clips": 1},
            {"index": 1, "name": "MIDI", "type": "midi", "clips": 1},
            {"index": 2, "name": "Loops", "type": "audio", "clips": 2},
        ],
    }
    fake.responses["get_session_snapshot"] = {"status": "success", "result": snapshot}

    def track_info(p):
        slots = {0: [{"index": 0, "has_clip": True}], 2: [{"index": 0, "has_clip": True}, {"index": 1, "has_clip": True}, {"index": 2, "has_clip": False}]}
        return {"status": "success", "result": {"clip_slots": slots.get(p["track_index"], [])}}

    def clip_info(p):
        paths = {(0, 0): "/music/a.wav", (2, 0): "/music/b.m4a", (2, 1): "/music/a.wav"}
        return {"status": "success", "result": {"is_audio_clip": True, "file_path": paths[(p["track_index"], p["clip_index"])]}}

    def arrangement(p):
        clips = {0: [{"file_path": "/music/c.mp3"}], 2: []}
        return {"status": "success", "result": {"clips": clips.get(p["track_index"], [])}}

    fake.responses["get_track_info"] = track_info
    fake.responses["get_clip_info"] = clip_info
    fake.responses["get_arrangement_clips"] = arrangement
    client = LiveClient("127.0.0.1", fake.port)
    try:
        paths = import_from_live(client)
    finally:
        client.close()
        fake.close()
    assert paths == [Path("/music/a.wav"), Path("/music/b.m4a"), Path("/music/c.mp3")]


def test_search_download_uses_spotdl_query(tmp_path):
    cmd = download_command("Low Orbit - Glass Harbor", tmp_path)
    assert cmd[0] == "spotdl" and "Low Orbit - Glass Harbor" in cmd
    assert classify_url("Low Orbit - Glass Harbor") == "search"


def test_import_from_live_adds_only_those_files(conn, tmp_path):
    from fableton.library.ingest import add_live_files
    from tests.test_scan import make_wav

    folder = tmp_path / "samples"
    a = make_wav(folder / "a.wav", title="A")
    make_wav(folder / "sibling.wav", title="Sibling")
    added = add_live_files(conn, [a, tmp_path / "missing.wav"])
    assert len(added) == 1
    titles = [r["title"] for r in conn.execute("select title from tracks")]
    assert titles == ["A"]
    assert conn.execute("select source from tracks").fetchone()["source"] == "live"
