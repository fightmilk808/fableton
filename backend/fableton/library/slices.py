"""Exact-length phrase slices for Live.

Live assigns a short import the power-of-two beat count whose tempo is nearest the
session tempo, and the API cannot move warp markers afterwards. So every clip Fableton
loads is cut to an exact power-of-two number of bars at the track's own tempo; whatever
Live picks is then that grid or its half or double, all of which play in time.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
CHANNELS = 2


class SliceError(Exception):
    """The slice could not be made; the message says why."""


def slice_path(stems_dir: Path, phrase_index: int, stem: str, bars: int = 8) -> Path:
    """Where the cached slice for a phrase and stem lives (`stem` is a stem name or `mix`).

    Eight-bar slices keep the original name; longer sections carry their bar count.
    """
    suffix = "" if bars == 8 else f"-{bars}b"
    return stems_dir / f"phrase-{phrase_index}{suffix}-{stem}.wav"


def _decode(src: Path) -> np.ndarray:
    """Stereo float32 at 44.1 kHz, via ffmpeg, so any input format works."""
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(src), "-f", "f32le", "-ac", str(CHANNELS), "-ar", str(SR), "-"],
        capture_output=True,
    )
    if out.returncode != 0:
        raise SliceError(out.stderr.decode(errors="replace").strip() or f"Could not decode {src.name}")
    return np.frombuffer(out.stdout, dtype=np.float32).reshape(-1, CHANNELS)


def phrase_slice(src: Path, dst: Path, start_s: float, bpm: float, bars: int) -> Path:
    """Write `dst`: exactly `bars` bars of `src` from `start_s` at `bpm`, 16-bit stereo WAV.

    Raises:
        SliceError: bars is not a power of two, bpm is not positive, or `src` is unreadable.
    """
    if bars <= 0 or bars & (bars - 1):
        raise SliceError(f"Bars must be a power of two, got {bars}")
    if bpm <= 0:
        raise SliceError("Tempo must be positive")
    if not src.exists():
        raise SliceError(f"File not found: {src.name}")
    samples = _decode(src)
    n = round(bars * 4 * 60.0 / bpm * SR)
    a = max(0, round(start_s * SR))
    seg = samples[a : a + n]
    if len(seg) < n:
        seg = np.vstack([seg, np.zeros((n - len(seg), CHANNELS), dtype=np.float32)])
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst, seg, SR, subtype="PCM_16")
    return dst


def whole_file(src: Path, dst: Path) -> Path:
    """Write `dst`: all of `src`, in any format ffmpeg reads, as a 16-bit stereo 44.1 kHz WAV.

    Raises:
        SliceError: `src` is missing or cannot be decoded.
    """
    if not src.exists():
        raise SliceError(f"File not found: {src.name}")
    samples = _decode(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst, samples, SR, subtype="PCM_16")
    return dst
