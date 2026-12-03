import subprocess

import pytest

from conftest import FakeRunner, make_tagged_flac, make_wav, needs_ffmpeg, song
from stemgrab import fetch


def test_list_tracks_reads_spotdls_save_file(tmp_path):
    runner = FakeRunner([song("One More Time", "Daft Punk", "Romanthony"), song("Aerodynamic", "Daft Punk")])
    tracks = fetch.list_tracks("https://open.spotify.com/album/x", tmp_path, runner)
    assert [(t.artist, t.title) for t in tracks] == [("Daft Punk", "One More Time"), ("Daft Punk", "Aerodynamic")]
    assert all(t.url.startswith("https://open.spotify.com/track/") for t in tracks)
    assert runner.calls[0][:3] == ["spotdl", "save", "https://open.spotify.com/album/x"]


def test_list_tracks_skips_entries_without_a_link(tmp_path):
    runner = FakeRunner([{"name": "Local file", "artist": "Me", "artists": ["Me"], "url": None}, song("Real", "Artist")])
    assert [t.title for t in fetch.list_tracks("x", tmp_path, runner)] == ["Real"]


def test_list_tracks_without_spotdl(tmp_path):
    def missing(cmd, **kwargs):
        raise FileNotFoundError("spotdl")

    with pytest.raises(fetch.FetchError, match="uv tool install spotdl"):
        fetch.list_tracks("x", tmp_path, missing)


def test_a_stalled_spotdl_times_out_with_a_hint(tmp_path):
    seen = {}

    def stall(cmd, **kwargs):
        seen.update(kwargs)
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    with pytest.raises(fetch.FetchError, match="rate-limiting"):
        fetch.list_tracks("x", tmp_path, stall, timeout=7)
    assert seen["timeout"] == 7


def test_list_tracks_when_spotdl_fails(tmp_path):
    def fail(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 2)

    with pytest.raises(fetch.FetchError, match="code 2"):
        fetch.list_tracks("x", tmp_path, fail)


def test_list_tracks_when_spotdl_writes_nothing(tmp_path):
    def silent(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0)

    with pytest.raises(fetch.FetchError, match="found nothing"):
        fetch.list_tracks("nonsense words", tmp_path, silent)


@needs_ffmpeg
def test_download_asks_for_the_untouched_opus_stream(tmp_path):
    entry = song("One More Time", "Daft Punk")
    runner = FakeRunner([entry])
    path = fetch.download_track(entry["url"], tmp_path / "dl", runner)
    assert path == tmp_path / "dl" / "Daft Punk - One More Time.flac"
    cmd = runner.calls[0]
    assert cmd[:3] == ["spotdl", "download", entry["url"]]
    assert cmd[cmd.index("--format") + 1] == "opus"
    assert cmd[cmd.index("--bitrate") + 1] == "disable"


def test_download_that_finds_no_match(tmp_path):
    entry = song("Obscure", "Nobody")
    runner = FakeRunner([entry], fail_download=("Obscure",))
    with pytest.raises(fetch.FetchError, match="downloaded nothing"):
        fetch.download_track(entry["url"], tmp_path / "dl", runner)


@needs_ffmpeg
def test_local_tracks_use_tags_then_file_names(tmp_path):
    tagged = make_tagged_flac(tmp_path / "music" / "whatever.flac", "Tagged Title", ["Tagged Artist", "Feature"])
    named = make_wav(tmp_path / "music" / "sub" / "Name Artist - Name Title.wav")
    bare = make_wav(tmp_path / "loose.wav")
    (tmp_path / "music" / "notes.txt").write_text("not audio")
    tracks = fetch.local_tracks([tmp_path / "music", bare])
    assert [(t.artist, t.title, t.path) for t in tracks] == [
        ("Name Artist", "Name Title", named),
        ("Tagged Artist", "Tagged Title", tagged),
        ("Unknown Artist", "loose", bare),
    ]


@pytest.mark.parametrize(
    ("stem", "expected"),
    [("A - B", ("A", "B")), ("A - B - C", ("A", "B - C")), ("No dash here", ("", "")), ("Jay-Z", ("", ""))],
)
def test_split_file_name(stem, expected):
    assert fetch.split_file_name(stem) == expected
