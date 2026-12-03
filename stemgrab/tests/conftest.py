"""Fakes for spotdl and demucs, and small real audio files made with the standard library and ffmpeg."""

from __future__ import annotations

import json
import math
import shutil
import struct
import subprocess
import wave
from pathlib import Path

import pytest
from mutagen.flac import FLAC, Picture

# A 1x1 PNG, enough for mutagen to embed and read back.
COVER_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
    "1f15c4890000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082"
)

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")


def make_wav(path: Path, seconds: float = 0.5, freq: float = 440.0, rate: int = 44100) -> Path:
    """A 16-bit stereo sine WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = bytearray()
    for i in range(int(seconds * rate)):
        sample = int(8000 * math.sin(2 * math.pi * freq * i / rate))
        frames += struct.pack("<hh", sample, sample)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(frames))
    return path


def make_tagged_flac(path: Path, title: str, artists: list[str], album: str = "", cover: bytes | None = COVER_PNG) -> Path:
    """A short FLAC tagged the way spotdl tags its downloads."""
    wav = make_wav(path.with_suffix(".src.wav"))
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(wav), str(path)], check=True)
    wav.unlink()
    audio = FLAC(path)
    audio["title"] = title
    audio["artist"] = artists
    if album:
        audio["album"] = album
    audio["date"] = "2001"
    if cover is not None:
        pic = Picture()
        pic.type = 3
        pic.mime = "image/png"
        pic.data = cover
        audio.add_picture(pic)
    audio.save()
    return path


class FakeRunner:
    """Stands in for subprocess.run: fakes spotdl and demucs, runs ffmpeg for real.

    Args:
        songs: What `spotdl save` lists, as spotdl's JSON dicts.
        fail_download: Song names whose download produces no file.
    """

    def __init__(self, songs: list[dict] | None = None, fail_download: tuple[str, ...] = ()):
        self.songs = songs or []
        self.fail_download = fail_download
        self.calls: list[list[str]] = []

    def kinds(self) -> list[str]:
        """"save", "download", "demucs" or "ffmpeg" for each call, in order."""
        out = []
        for cmd in self.calls:
            if cmd[0] == "spotdl":
                out.append(cmd[1])
            elif "demucs" in cmd:
                out.append("demucs")
            else:
                out.append(cmd[0])
        return out

    def __call__(self, cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
        self.calls.append(list(cmd))
        if cmd[0] == "spotdl" and cmd[1] == "save":
            Path(cmd[cmd.index("--save-file") + 1]).write_text(json.dumps(self.songs), encoding="utf-8")
        elif cmd[0] == "spotdl" and cmd[1] == "download":
            song = next(s for s in self.songs if s["url"] == cmd[2])
            if song["name"] not in self.fail_download:
                template = cmd[cmd.index("--output") + 1]
                target = template.replace("{artist}", song["artist"]).replace("{title}", song["name"]).replace("{output-ext}", "flac")
                make_tagged_flac(Path(target), song["name"], song["artists"], song.get("album_name", ""))
        elif "demucs" in cmd:
            out = Path(cmd[cmd.index("-o") + 1]) / "htdemucs_ft"
            for i, stem in enumerate(("vocals", "drums", "bass", "other")):
                make_wav(out / f"{stem}.wav", freq=220.0 * (i + 1))
        else:
            return subprocess.run(cmd, **kwargs)
        return subprocess.CompletedProcess(cmd, 0, "", "")


def song(name: str, artist: str, *more_artists: str, album: str = "Album") -> dict:
    """One entry of spotdl's save file."""
    return {
        "name": name,
        "artist": artist,
        "artists": [artist, *more_artists],
        "album_name": album,
        "url": f"https://open.spotify.com/track/{abs(hash((name, artist))) % 10**8:08d}",
    }
