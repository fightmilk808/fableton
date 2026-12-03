"""Where finished files go, what they are called, and how they get there safely."""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path

Runner = Callable[..., subprocess.CompletedProcess]

DEFAULT_OUT = "~/Music/Stems"
OUT_ENV = "STEMGRAB_OUT"
EXTENSIONS = {"flac": ".flac", "alac": ".m4a"}
CODECS = {"flac": ["-c:a", "flac", "-sample_fmt", "s16"], "alac": ["-c:a", "alac", "-sample_fmt", "s16p"]}
STEM_LABELS = ("Vocals", "Drums", "Bass", "Other")
MAX_NAME_BYTES = 100
_FORBIDDEN = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
_ERROR_TAIL = 500


class EncodeError(RuntimeError):
    """ffmpeg could not encode a file."""


def resolve_out(cli_value: str | None, env: Mapping[str, str] = os.environ) -> Path:
    """The output folder: `--out`, then $STEMGRAB_OUT, then ~/Music/Stems."""
    chosen = cli_value or env.get(OUT_ENV) or DEFAULT_OUT
    return Path(chosen).expanduser()


def safe_name(text: str, fallback: str) -> str:
    """A file or folder name that works on macOS, Windows, Linux and in MEGA.

    Characters that are not allowed become "_", leading dots (hidden files) and trailing
    dots or spaces go, and the name is cut to MAX_NAME_BYTES of UTF-8.
    """
    name = _FORBIDDEN.sub("_", text)
    name = re.sub(r"\s+", " ", name).strip().lstrip(".").rstrip(". ")
    name = name.encode("utf-8")[:MAX_NAME_BYTES].decode("utf-8", errors="ignore").rstrip(". ")
    if not name:
        return fallback
    if name.split(".")[0].upper() in _WINDOWS_RESERVED:
        name = f"{name}_"
    return name


def track_dir(out: Path, artist: str, title: str) -> Path:
    """`<out>/<Artist>/<Title>`."""
    return out / safe_name(artist, "Unknown Artist") / safe_name(title, "Unknown Title")


def stem_filename(artist: str, title: str, label: str, fmt: str) -> str:
    """`<Artist> - <Title> (<Label>).flac` (or .m4a for ALAC)."""
    return f"{_base(artist, title)} ({label}){EXTENSIONS[fmt]}"


def original_filename(artist: str, title: str, fmt: str) -> str:
    """`<Artist> - <Title>.flac` (or .m4a for ALAC): the full mix, kept beside its stems."""
    return f"{_base(artist, title)}{EXTENSIONS[fmt]}"


def is_done(dest: Path, artist: str, title: str, fmt: str) -> bool:
    """True when all four stems are already in `dest`, so the track can be skipped."""
    return all(_non_empty(dest / stem_filename(artist, title, label, fmt)) for label in STEM_LABELS)


def encode(src: Path, out_path: Path, fmt: str, runner: Runner = subprocess.run) -> None:
    """Encode any audio file to 16-bit FLAC or ALAC with ffmpeg, without its old tags.

    Raises:
        EncodeError: ffmpeg is missing or failed.
    """
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src)]
    cmd += ["-map", "0:a:0", "-map_metadata", "-1", *CODECS[fmt], str(out_path)]
    try:
        result = runner(cmd, capture_output=True, text=True)
    except FileNotFoundError:
        raise EncodeError("ffmpeg is not installed") from None
    if result.returncode != 0:
        raise EncodeError(f"ffmpeg failed on {src.name}: {(result.stderr or '').strip()[-_ERROR_TAIL:]}")


def place(src: Path, dest: Path) -> None:
    """Copy a finished file into the output folder so it appears all at once.

    The bytes go to a hidden `.<name>.part` file beside `dest` first and are renamed into
    place only when complete, so a sync client (MEGA, Dropbox, iCloud) never uploads half
    a file. An existing `dest` is replaced.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.part")
    try:
        with src.open("rb") as reader, tmp.open("wb") as writer:
            while chunk := reader.read(1 << 20):
                writer.write(chunk)
            writer.flush()
            os.fsync(writer.fileno())
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def _base(artist: str, title: str) -> str:
    return f"{safe_name(artist, 'Unknown Artist')} - {safe_name(title, 'Unknown Title')}"


def _non_empty(path: Path) -> bool:
    try:
        return path.stat().st_size > 0
    except OSError:
        return False
