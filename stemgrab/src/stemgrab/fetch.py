"""Where tracks come from: spotdl (a link or a search) or audio files already on disk."""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from stemgrab import tags

Runner = Callable[..., subprocess.CompletedProcess]

AUDIO_EXTS = (".opus", ".ogg", ".m4a", ".mp3", ".flac", ".wav", ".aiff", ".aif", ".webm")
# YouTube Music's own Opus stream, copied without re-encoding: the best input Demucs can get.
SPOTDL_FORMAT = ("--format", "opus", "--bitrate", "disable")
DEFAULT_TIMEOUT_S = 300
UNKNOWN_ARTIST = "Unknown Artist"
UNKNOWN_TITLE = "Unknown Title"
RATE_LIMIT_HINT = (
    "Spotify is probably rate-limiting spotdl's shared login. Make your own free app at "
    "https://developer.spotify.com/dashboard and give spotdl its client id and secret "
    "(see 'When spotdl hangs' in the README)."
)


class FetchError(RuntimeError):
    """spotdl is missing, failed, stalled, or brought back nothing."""


@dataclass(frozen=True)
class Track:
    """One track to split.

    Attributes:
        artist: Main artist, used for the folder and file names.
        title: Track title, used for the folder and file names.
        url: Spotify link that spotdl downloads; empty for a local file.
        path: The audio file when it is already on disk.
    """

    artist: str
    title: str
    url: str = ""
    path: Path | None = None


def list_tracks(query: str, work_dir: Path, runner: Runner = subprocess.run, timeout: int = DEFAULT_TIMEOUT_S) -> list[Track]:
    """Ask spotdl what a link or search points at, without downloading anything.

    Args:
        query: Spotify track, album or playlist link, or search text.
        work_dir: Scratch folder for spotdl's list file.
        runner: Runs a command; `subprocess.run` or a fake in tests.
        timeout: Seconds before giving up on spotdl.

    Returns:
        The tracks, in spotdl's order.

    Raises:
        FetchError: spotdl is missing, failed, stalled, or wrote no list.
    """
    save_file = work_dir / "tracks.spotdl"
    _run_spotdl(["spotdl", "save", query, "--save-file", str(save_file)], work_dir, runner, timeout)
    if not save_file.exists():
        raise FetchError(f"spotdl found nothing for {query!r}")
    try:
        songs = json.loads(save_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise FetchError(f"spotdl wrote a list stemgrab cannot read: {e}") from None
    tracks = []
    for song in songs:
        url = song.get("url")
        if not url:
            continue
        artists = song.get("artists") or []
        artist = song.get("artist") or (artists[0] if artists else "") or UNKNOWN_ARTIST
        tracks.append(Track(artist=artist, title=song.get("name") or UNKNOWN_TITLE, url=url))
    return tracks


def download_track(url: str, dest_dir: Path, runner: Runner = subprocess.run, timeout: int = DEFAULT_TIMEOUT_S) -> Path:
    """Download one track with spotdl into `dest_dir` and return the file.

    Raises:
        FetchError: spotdl is missing, failed, stalled, or left no audio file.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    template = str(dest_dir / "{artist} - {title}.{output-ext}")
    _run_spotdl(["spotdl", "download", url, "--output", template, *SPOTDL_FORMAT], dest_dir, runner, timeout)
    files = sorted(p for p in dest_dir.iterdir() if p.suffix.lower() in AUDIO_EXTS)
    if not files:
        raise FetchError("spotdl downloaded nothing (no match on YouTube Music?)")
    return files[0]


def local_tracks(paths: Iterable[Path]) -> list[Track]:
    """Audio files given on the command line; folders are searched for audio files.

    Artist and title come from the file's tags, then from an "Artist - Title" file name.
    """
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            files.extend(sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in AUDIO_EXTS))
        elif p.suffix.lower() in AUDIO_EXTS:
            files.append(p)
    tracks = []
    for f in files:
        source = tags.read_source_tags(f)
        name_artist, name_title = split_file_name(f.stem)
        artist = (source.artists[0] if source.artists else "") or name_artist or UNKNOWN_ARTIST
        title = source.title or name_title or f.stem
        tracks.append(Track(artist=artist, title=title, path=f))
    return tracks


def split_file_name(stem: str) -> tuple[str, str]:
    """("Artist", "Title") from "Artist - Title"; ("", "") when the name has no " - "."""
    parts = re.split(r"\s+-\s+", stem, maxsplit=1)
    if len(parts) != 2:
        return "", ""
    return parts[0].strip(), parts[1].strip()


def _run_spotdl(cmd: list[str], cwd: Path, runner: Runner, timeout: int) -> None:
    """Run spotdl with its output on the terminal, so its progress shows."""
    try:
        result = runner(cmd, cwd=cwd, timeout=timeout)
    except FileNotFoundError:
        raise FetchError("spotdl is not installed. Install it with: uv tool install spotdl") from None
    except subprocess.TimeoutExpired:
        raise FetchError(f"spotdl got no answer in {timeout} s. {RATE_LIMIT_HINT}") from None
    if result.returncode != 0:
        raise FetchError(f"spotdl exited with code {result.returncode} (its output is above)")
