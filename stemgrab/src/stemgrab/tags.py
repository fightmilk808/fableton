"""Tags: read what spotdl embedded in the download, write them onto each stem."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path

from mutagen import File as MutagenFile
from mutagen import MutagenError
from mutagen.flac import FLAC, Picture
from mutagen.mp4 import MP4, MP4Cover, MP4FreeForm

FRONT_COVER = 3
MP4_KEY = "----:com.apple.iTunes:initialkey"


@dataclass(frozen=True)
class Cover:
    """Embedded cover art."""

    data: bytes
    mime: str


@dataclass(frozen=True)
class Tags:
    """The tags stemgrab reads and writes. Empty strings and None mean "not set"."""

    title: str = ""
    artists: tuple[str, ...] = ()
    album: str = ""
    album_artist: str = ""
    date: str = ""
    genre: str = ""
    track: int | None = None
    track_total: int | None = None
    bpm: int | None = None
    key: str = ""
    cover: Cover | None = None

    @property
    def artist(self) -> str:
        """All artists in one string, as most players show them."""
        return ", ".join(self.artists)


def read_source_tags(path: Path) -> Tags:
    """Title, artists, album, date, genre and cover art from any common audio file.

    A file mutagen cannot read gives empty tags rather than an error.
    """
    try:
        easy = MutagenFile(path, easy=True)
    except MutagenError:
        return Tags()
    if easy is None or easy.tags is None:
        return Tags(cover=read_cover(path))

    def values(key: str) -> list[str]:
        try:
            raw = easy.tags.get(key) or []
        except (KeyError, ValueError):
            return []
        return [str(v).strip() for v in raw if str(v).strip()]

    def first(key: str) -> str:
        found = values(key)
        return found[0] if found else ""

    return Tags(
        title=first("title"),
        artists=tuple(values("artist")),
        album=first("album"),
        album_artist=first("albumartist"),
        date=first("date"),
        genre=first("genre"),
        cover=read_cover(path),
    )


def read_cover(path: Path) -> Cover | None:
    """The front cover (or the first picture) embedded in an MP3, M4A, FLAC, Ogg or Opus file."""
    try:
        audio = MutagenFile(path)
    except MutagenError:
        return None
    if audio is None:
        return None
    if isinstance(audio, FLAC):
        return _best_picture(audio.pictures)
    if audio.tags is None:
        return None
    if isinstance(audio, MP4):
        covers = audio.tags.get("covr") or []
        if not covers:
            return None
        cover = covers[0]
        mime = "image/png" if cover.imageformat == MP4Cover.FORMAT_PNG else "image/jpeg"
        return Cover(bytes(cover), mime)
    if hasattr(audio.tags, "getall"):  # ID3: MP3, AIFF, WAV
        frames = audio.tags.getall("APIC")
        front = [f for f in frames if f.type == FRONT_COVER] or frames
        return Cover(front[0].data, front[0].mime or "image/jpeg") if front else None
    blocks = audio.tags.get("metadata_block_picture") or []  # Ogg Vorbis and Opus
    pictures = []
    for block in blocks:
        try:
            pictures.append(Picture(base64.b64decode(block)))
        except (ValueError, MutagenError):
            continue
    return _best_picture(pictures)


def stem_tags(source: Tags, artist: str, title: str, label: str, number: int, total: int, bpm: int | None, key: str) -> Tags:
    """Tags for one stem: "<Title> (<Label>)" on the album "<Title> [Stems]", track `number` of `total`."""
    return Tags(
        title=f"{title} ({label})",
        artists=source.artists or (artist,),
        album=f"{title} [Stems]",
        album_artist=artist,
        date=source.date,
        genre=source.genre,
        track=number,
        track_total=total,
        bpm=bpm,
        key=key,
        cover=source.cover,
    )


def original_tags(source: Tags, artist: str, title: str, bpm: int | None, key: str) -> Tags:
    """Tags for the original mix kept beside the stems: the source's own tags plus BPM and key."""
    return Tags(
        title=title,
        artists=source.artists or (artist,),
        album=source.album,
        album_artist=source.album_artist or artist,
        date=source.date,
        genre=source.genre,
        bpm=bpm,
        key=key,
        cover=source.cover,
    )


def write_tags(path: Path, tags: Tags) -> None:
    """Replace the tags on a .flac or .m4a (ALAC) file.

    Raises:
        ValueError: the file is neither .flac nor .m4a.
    """
    suffix = path.suffix.lower()
    if suffix == ".flac":
        _write_flac(path, tags)
    elif suffix == ".m4a":
        _write_mp4(path, tags)
    else:
        raise ValueError(f"Can only tag .flac and .m4a files, not {path.name}")


def _write_flac(path: Path, tags: Tags) -> None:
    audio = FLAC(path)
    if audio.tags is None:
        audio.add_tags()
    audio.tags.clear()
    fields = {
        "title": tags.title,
        "artist": list(tags.artists),
        "album": tags.album,
        "albumartist": tags.album_artist,
        "date": tags.date,
        "genre": tags.genre,
        "tracknumber": str(tags.track) if tags.track else "",
        "tracktotal": str(tags.track_total) if tags.track_total else "",
        "bpm": str(tags.bpm) if tags.bpm else "",
        "initialkey": tags.key,
    }
    for name, value in fields.items():
        if value:
            audio[name] = value
    audio.clear_pictures()
    if tags.cover is not None:
        picture = Picture()
        picture.type = FRONT_COVER
        picture.mime = tags.cover.mime
        picture.data = tags.cover.data
        audio.add_picture(picture)
    audio.save()


def _write_mp4(path: Path, tags: Tags) -> None:
    audio = MP4(path)
    if audio.tags is None:
        audio.add_tags()
    audio.tags.clear()
    text = {
        "\xa9nam": tags.title,
        "\xa9ART": tags.artist,
        "\xa9alb": tags.album,
        "aART": tags.album_artist,
        "\xa9day": tags.date,
        "\xa9gen": tags.genre,
    }
    for atom, value in text.items():
        if value:
            audio.tags[atom] = [value]
    if tags.track:
        audio.tags["trkn"] = [(tags.track, tags.track_total or 0)]
    if tags.bpm:
        audio.tags["tmpo"] = [tags.bpm]
    if tags.key:
        audio.tags[MP4_KEY] = [MP4FreeForm(tags.key.encode("utf-8"))]
    if tags.cover is not None and tags.cover.mime in ("image/jpeg", "image/png"):
        fmt = MP4Cover.FORMAT_PNG if tags.cover.mime == "image/png" else MP4Cover.FORMAT_JPEG
        audio.tags["covr"] = [MP4Cover(tags.cover.data, imageformat=fmt)]
    audio.save()


def _best_picture(pictures: list[Picture]) -> Cover | None:
    if not pictures:
        return None
    front = [p for p in pictures if p.type == FRONT_COVER] or pictures
    return Cover(front[0].data, front[0].mime or "image/jpeg")
