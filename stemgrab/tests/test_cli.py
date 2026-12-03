import pytest
from mutagen.flac import FLAC
from mutagen.mp4 import MP4

from conftest import COVER_PNG, FakeRunner, make_tagged_flac, needs_ffmpeg, song
from stemgrab import cli

pytestmark = needs_ffmpeg

LINK = "https://open.spotify.com/playlist/x"
STEMS = ("Vocals", "Drums", "Bass", "Other")


def run(argv, runner):
    return cli.main([*argv, "--device", "mps", "--no-analysis"], runner=runner)


def stem_paths(out, artist, title, ext=".flac"):
    folder = out / artist / title
    return [folder / f"{artist} - {title} ({label}){ext}" for label in STEMS]


def test_a_playlist_lands_as_artist_title_folders(tmp_path):
    out = tmp_path / "out"
    runner = FakeRunner([song("One More Time", "Daft Punk", "Romanthony", album="Discovery"), song("Teardrop", "Massive Attack")])
    assert run([LINK, "--out", str(out)], runner) == 0
    for artist, title in (("Daft Punk", "One More Time"), ("Massive Attack", "Teardrop")):
        assert all(p.exists() for p in stem_paths(out, artist, title))
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert len(files) == 8
    assert not [f for f in files if f.endswith(".part") or "/." in f]
    assert runner.kinds().count("download") == 2
    assert runner.kinds().count("demucs") == 2


def test_stems_carry_the_sources_tags(tmp_path):
    out = tmp_path / "out"
    run(["Daft Punk One More Time", "--out", str(out)], FakeRunner([song("One More Time", "Daft Punk", "Romanthony", album="Discovery")]))
    for number, path in enumerate(stem_paths(out, "Daft Punk", "One More Time"), start=1):
        audio = FLAC(path)
        assert audio["title"] == [f"One More Time ({STEMS[number - 1]})"]
        assert audio["artist"] == ["Daft Punk", "Romanthony"]
        assert audio["album"] == ["One More Time [Stems]"]
        assert audio["albumartist"] == ["Daft Punk"]
        assert audio["tracknumber"] == [str(number)]
        assert audio["tracktotal"] == ["4"]
        assert audio.pictures[0].data == COVER_PNG


def test_search_text_in_several_words_is_one_query(tmp_path):
    runner = FakeRunner([song("Teardrop", "Massive Attack")])
    run(["Massive", "Attack", "Teardrop", "--out", str(tmp_path)], runner)
    assert runner.calls[0][:3] == ["spotdl", "save", "Massive Attack Teardrop"]


def test_alac_makes_tagged_m4a(tmp_path):
    out = tmp_path / "out"
    run([LINK, "--out", str(out), "--format", "alac"], FakeRunner([song("Teardrop", "Massive Attack")]))
    paths = stem_paths(out, "Massive Attack", "Teardrop", ".m4a")
    audio = MP4(paths[0])
    assert audio.info.codec == "alac"
    assert audio["\xa9nam"] == ["Teardrop (Vocals)"]
    assert audio["trkn"] == [(1, 4)]


def test_rerun_skips_finished_tracks_before_downloading(tmp_path, capsys):
    out = tmp_path / "out"
    songs = [song("One More Time", "Daft Punk"), song("Teardrop", "Massive Attack")]
    run([LINK, "--out", str(out)], FakeRunner(songs[:1]))
    runner = FakeRunner(songs)
    assert run([LINK, "--out", str(out)], runner) == 0
    assert runner.kinds().count("download") == 1
    assert runner.kinds().count("demucs") == 1
    assert "1 new, 1 skipped, 0 failed" in capsys.readouterr().out


def test_a_half_finished_track_is_redone(tmp_path):
    out = tmp_path / "out"
    entry = song("Teardrop", "Massive Attack")
    run([LINK, "--out", str(out)], FakeRunner([entry]))
    stem_paths(out, "Massive Attack", "Teardrop")[3].unlink()
    runner = FakeRunner([entry])
    run([LINK, "--out", str(out)], runner)
    assert runner.kinds().count("demucs") == 1
    assert all(p.exists() for p in stem_paths(out, "Massive Attack", "Teardrop"))


def test_with_original_keeps_the_full_mix(tmp_path):
    out = tmp_path / "out"
    run([LINK, "--out", str(out), "--with-original"], FakeRunner([song("Teardrop", "Massive Attack", album="Mezzanine")]))
    original = out / "Massive Attack" / "Teardrop" / "Massive Attack - Teardrop.flac"
    audio = FLAC(original)
    assert audio["title"] == ["Teardrop"]
    assert audio["album"] == ["Mezzanine"]
    assert "tracknumber" not in audio


def test_out_falls_back_to_the_env_var(tmp_path, monkeypatch):
    monkeypatch.setenv("STEMGRAB_OUT", str(tmp_path / "from-env"))
    run([LINK], FakeRunner([song("Teardrop", "Massive Attack")]))
    assert all(p.exists() for p in stem_paths(tmp_path / "from-env", "Massive Attack", "Teardrop"))


def test_one_failed_track_does_not_stop_the_rest(tmp_path, capsys):
    out = tmp_path / "out"
    runner = FakeRunner([song("Obscure", "Nobody"), song("Teardrop", "Massive Attack")], fail_download=("Obscure",))
    assert run([LINK, "--out", str(out)], runner) == 1
    assert all(p.exists() for p in stem_paths(out, "Massive Attack", "Teardrop"))
    assert not (out / "Nobody").exists()
    assert "1 new, 0 skipped, 1 failed" in capsys.readouterr().out


def test_local_files_skip_spotdl(tmp_path):
    out = tmp_path / "out"
    src = make_tagged_flac(tmp_path / "in" / "x.flac", "Teardrop", ["Massive Attack"])
    runner = FakeRunner()
    assert run([str(src), "--out", str(out)], runner) == 0
    assert "save" not in runner.kinds() and "download" not in runner.kinds()
    assert all(p.exists() for p in stem_paths(out, "Massive Attack", "Teardrop"))


def test_a_stalled_spotdl_ends_the_run_with_a_message(tmp_path, capsys):
    import subprocess

    def stall(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    assert run([LINK, "--out", str(tmp_path), "--timeout", "5"], stall) == 1
    assert "no answer in 5 s" in capsys.readouterr().err


def test_nothing_found(tmp_path, capsys):
    assert run(["zzzz", "--out", str(tmp_path)], FakeRunner([])) == 1
    assert "no tracks found" in capsys.readouterr().err


def test_cpu_gets_a_warning(tmp_path, capsys):
    cli.main([LINK, "--out", str(tmp_path), "--device", "cpu", "--no-analysis"], runner=FakeRunner([song("Teardrop", "Massive Attack")]))
    assert "runs on the CPU" in capsys.readouterr().err


def test_auto_device_is_passed_to_demucs(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.separate, "pick_device", lambda: "cuda")
    runner = FakeRunner([song("Teardrop", "Massive Attack")])
    cli.main([LINK, "--out", str(tmp_path), "--no-analysis"], runner=runner)
    demucs = next(c for c in runner.calls if "demucs" in c)
    assert demucs[demucs.index("-d") + 1] == "cuda"


def test_missing_ffmpeg(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    assert run([LINK, "--out", str(tmp_path)], FakeRunner()) == 1
    assert "needs ffmpeg" in capsys.readouterr().err


def test_bad_format_is_a_usage_error():
    with pytest.raises(SystemExit) as e:
        cli.main([LINK, "--format", "mp3"])
    assert e.value.code == 2
