from pathlib import Path

import pytest

from stemgrab import output


def test_out_prefers_flag_then_env_then_default(tmp_path):
    env = {"STEMGRAB_OUT": str(tmp_path / "env")}
    assert output.resolve_out(str(tmp_path / "flag"), env) == tmp_path / "flag"
    assert output.resolve_out(None, env) == tmp_path / "env"
    assert output.resolve_out(None, {}) == Path("~/Music/Stems").expanduser()


def test_out_expands_home():
    assert output.resolve_out("~/MEGA/Stems", {}) == Path.home() / "MEGA" / "Stems"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("AC/DC", "AC_DC"),
        ('What? "Now": <Yes>|No*', "What_ _Now__ _Yes__No_"),
        ("  .hidden name.  ", "hidden name"),
        ("Beyoncé", "Beyoncé"),
        ("CON", "CON_"),
        ("", "Fallback"),
        ("...", "Fallback"),
    ],
)
def test_safe_name(raw, expected):
    assert output.safe_name(raw, "Fallback") == expected


def test_safe_name_cuts_long_names_on_a_character_boundary():
    name = output.safe_name("é" * 200, "x")
    assert len(name.encode("utf-8")) <= output.MAX_NAME_BYTES
    assert set(name) == {"é"}


def test_layout_is_artist_title_then_named_stems(tmp_path):
    assert output.track_dir(tmp_path, "Daft Punk", "One More Time") == tmp_path / "Daft Punk" / "One More Time"
    assert output.stem_filename("Daft Punk", "One More Time", "Vocals", "flac") == "Daft Punk - One More Time (Vocals).flac"
    assert output.stem_filename("Daft Punk", "One More Time", "Bass", "alac") == "Daft Punk - One More Time (Bass).m4a"
    assert output.original_filename("Daft Punk", "One More Time", "flac") == "Daft Punk - One More Time.flac"


def test_is_done_needs_all_four_non_empty_stems(tmp_path):
    dest = output.track_dir(tmp_path, "A", "T")
    dest.mkdir(parents=True)
    for label in ("Vocals", "Drums", "Bass"):
        (dest / output.stem_filename("A", "T", label, "flac")).write_bytes(b"x")
    assert not output.is_done(dest, "A", "T", "flac")
    other = dest / output.stem_filename("A", "T", "Other", "flac")
    other.write_bytes(b"")
    assert not output.is_done(dest, "A", "T", "flac")
    other.write_bytes(b"x")
    assert output.is_done(dest, "A", "T", "flac")
    assert not output.is_done(dest, "A", "T", "alac")


def test_place_leaves_only_the_finished_file(tmp_path):
    src = tmp_path / "work" / "a.flac"
    src.parent.mkdir()
    src.write_bytes(b"new audio")
    dest = tmp_path / "out" / "Artist" / "Title" / "a.flac"
    output.place(src, dest)
    assert dest.read_bytes() == b"new audio"
    assert [p.name for p in dest.parent.iterdir()] == ["a.flac"]
    assert src.exists()


def test_place_replaces_an_older_file(tmp_path):
    dest = tmp_path / "a.flac"
    dest.write_bytes(b"old")
    src = tmp_path / "src.flac"
    src.write_bytes(b"new")
    output.place(src, dest)
    assert dest.read_bytes() == b"new"


def test_place_cleans_up_when_the_copy_fails(tmp_path):
    dest = tmp_path / "out" / "a.flac"
    with pytest.raises(FileNotFoundError):
        output.place(tmp_path / "missing.flac", dest)
    assert list(dest.parent.iterdir()) == []


def test_encode_reports_ffmpeg_errors(tmp_path):
    def failing(cmd, **kwargs):
        import subprocess

        return subprocess.CompletedProcess(cmd, 1, "", "Invalid data found when processing input")

    with pytest.raises(output.EncodeError, match="Invalid data"):
        output.encode(tmp_path / "x.wav", tmp_path / "x.flac", "flac", failing)


def test_encode_without_ffmpeg(tmp_path):
    def missing(cmd, **kwargs):
        raise FileNotFoundError(cmd[0])

    with pytest.raises(output.EncodeError, match="not installed"):
        output.encode(tmp_path / "x.wav", tmp_path / "x.flac", "flac", missing)
