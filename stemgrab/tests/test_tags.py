import subprocess

import pytest
from mutagen.flac import FLAC
from mutagen.id3 import APIC, ID3, TALB, TIT2, TPE1
from mutagen.mp4 import MP4, MP4Cover
from mutagen.oggopus import OggOpus

from conftest import COVER_PNG, make_tagged_flac, make_wav, needs_ffmpeg
from stemgrab import output, tags

pytestmark = needs_ffmpeg

SOURCE = tags.Tags(
    title="One More Time",
    artists=("Daft Punk", "Romanthony"),
    album="Discovery",
    date="2001",
    genre="French House",
    cover=tags.Cover(COVER_PNG, "image/png"),
)


def encoded(tmp_path, fmt):
    path = tmp_path / f"stem{output.EXTENSIONS[fmt]}"
    output.encode(make_wav(tmp_path / "stem.wav"), path, fmt)
    return path


def test_stem_tags_name_the_stem_and_its_album():
    t = tags.stem_tags(SOURCE, "Daft Punk", "One More Time", "Vocals", 1, 4, 123, "F#m")
    assert t.title == "One More Time (Vocals)"
    assert t.artist == "Daft Punk, Romanthony"
    assert t.album == "One More Time [Stems]"
    assert t.album_artist == "Daft Punk"
    assert (t.track, t.track_total, t.bpm, t.key) == (1, 4, 123, "F#m")
    assert t.cover == SOURCE.cover


def test_stem_tags_fall_back_to_the_folder_artist():
    t = tags.stem_tags(tags.Tags(), "Daft Punk", "One More Time", "Bass", 3, 4, None, "")
    assert t.artists == ("Daft Punk",)


def test_flac_tags_round_trip(tmp_path):
    path = encoded(tmp_path, "flac")
    tags.write_tags(path, tags.stem_tags(SOURCE, "Daft Punk", "One More Time", "Drums", 2, 4, 123, "F#m"))
    audio = FLAC(path)
    assert audio["title"] == ["One More Time (Drums)"]
    assert audio["artist"] == ["Daft Punk", "Romanthony"]
    assert audio["album"] == ["One More Time [Stems]"]
    assert audio["albumartist"] == ["Daft Punk"]
    assert audio["tracknumber"] == ["2"]
    assert audio["tracktotal"] == ["4"]
    assert audio["date"] == ["2001"]
    assert audio["genre"] == ["French House"]
    assert audio["bpm"] == ["123"]
    assert audio["initialkey"] == ["F#m"]
    assert audio.pictures[0].data == COVER_PNG
    assert audio.pictures[0].type == 3
    assert "encoder" not in audio


def test_alac_tags_round_trip(tmp_path):
    path = encoded(tmp_path, "alac")
    tags.write_tags(path, tags.stem_tags(SOURCE, "Daft Punk", "One More Time", "Other", 4, 4, 123, "F#m"))
    audio = MP4(path)
    assert audio.info.codec == "alac"
    assert audio["\xa9nam"] == ["One More Time (Other)"]
    assert audio["\xa9ART"] == ["Daft Punk, Romanthony"]
    assert audio["\xa9alb"] == ["One More Time [Stems]"]
    assert audio["aART"] == ["Daft Punk"]
    assert audio["trkn"] == [(4, 4)]
    assert audio["tmpo"] == [123]
    assert bytes(audio[tags.MP4_KEY][0]) == b"F#m"
    cover = audio["covr"][0]
    assert bytes(cover) == COVER_PNG and cover.imageformat == MP4Cover.FORMAT_PNG


def test_write_tags_replaces_old_tags(tmp_path):
    path = encoded(tmp_path, "flac")
    tags.write_tags(path, SOURCE)
    tags.write_tags(path, tags.Tags(title="New", artists=("Someone",)))
    audio = FLAC(path)
    assert audio["title"] == ["New"]
    assert "album" not in audio
    assert audio.pictures == []


def test_write_tags_rejects_other_formats(tmp_path):
    with pytest.raises(ValueError):
        tags.write_tags(tmp_path / "x.wav", SOURCE)


def test_read_flac_source(tmp_path):
    src = make_tagged_flac(tmp_path / "a.flac", "Title", ["Artist", "Feature"], "Album")
    t = tags.read_source_tags(src)
    assert (t.title, t.artists, t.album, t.date) == ("Title", ("Artist", "Feature"), "Album", "2001")
    assert t.cover == tags.Cover(COVER_PNG, "image/png")


def test_read_mp3_source(tmp_path):
    src = tmp_path / "a.mp3"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(make_wav(tmp_path / "a.wav")), str(src)], check=True)
    id3 = ID3()
    id3.add(TIT2(encoding=3, text="Title"))
    id3.add(TPE1(encoding=3, text="Artist"))
    id3.add(TALB(encoding=3, text="Album"))
    id3.add(APIC(encoding=3, mime="image/jpeg", type=3, desc="Cover", data=b"jpeg bytes"))
    id3.save(src)
    t = tags.read_source_tags(src)
    assert (t.title, t.artists, t.album) == ("Title", ("Artist",), "Album")
    assert t.cover == tags.Cover(b"jpeg bytes", "image/jpeg")


def test_read_m4a_source(tmp_path):
    src = tmp_path / "a.m4a"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(make_wav(tmp_path / "a.wav")), "-c:a", "aac", str(src)], check=True)
    audio = MP4(src)
    audio["\xa9nam"] = ["Title"]
    audio["\xa9ART"] = ["Artist"]
    audio["covr"] = [MP4Cover(b"jpeg bytes", imageformat=MP4Cover.FORMAT_JPEG)]
    audio.save()
    t = tags.read_source_tags(src)
    assert (t.title, t.artists) == ("Title", ("Artist",))
    assert t.cover == tags.Cover(b"jpeg bytes", "image/jpeg")


def test_read_opus_source(tmp_path):
    import base64

    from mutagen.flac import Picture

    src = tmp_path / "a.opus"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(make_wav(tmp_path / "a.wav")), "-c:a", "libopus", str(src)], check=True)
    audio = OggOpus(src)
    audio["title"] = "Title"
    audio["artist"] = ["Artist", "Feature"]
    pic = Picture()
    pic.type, pic.mime, pic.data = 3, "image/jpeg", b"jpeg bytes"
    audio["metadata_block_picture"] = [base64.b64encode(pic.write()).decode("ascii")]
    audio.save()
    t = tags.read_source_tags(src)
    assert (t.title, t.artists) == ("Title", ("Artist", "Feature"))
    assert t.cover == tags.Cover(b"jpeg bytes", "image/jpeg")


def test_untagged_and_unreadable_sources_give_empty_tags(tmp_path):
    assert tags.read_source_tags(make_wav(tmp_path / "plain.wav")) == tags.Tags()
    junk = tmp_path / "junk.mp3"
    junk.write_bytes(b"not audio at all")
    assert tags.read_source_tags(junk).title == ""
