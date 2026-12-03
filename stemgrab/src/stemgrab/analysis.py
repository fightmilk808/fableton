"""Optional BPM and key tags, estimated with librosa from the stems (a few seconds per track)."""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

KEY_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
# Krumhansl-Kessler key profiles, starting on the tonic.
MAJOR_PROFILE = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
MINOR_PROFILE = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)
SAMPLE_RATE = 22050
MAX_SECONDS = 240


def estimate(stems: Mapping[str, Path]) -> tuple[int | None, str]:
    """(BPM, key) for one track: tempo from the drums, key from the bass and other stems.

    Any failure prints a warning and returns (None, ""), so the stems still get written,
    just without these two tags.
    """
    try:
        bpm = estimate_bpm(stems["Drums"])
        key = estimate_key([stems["Bass"], stems["Other"]])
    except Exception as e:  # noqa: BLE001 - a tag is not worth losing the track over
        print(f"  BPM and key skipped: {type(e).__name__}: {e}", file=sys.stderr)
        return None, ""
    return bpm, key


def estimate_bpm(path: Path) -> int | None:
    """Whole-number tempo from librosa's beat tracker; None when it finds no beat."""
    import librosa
    import numpy as np

    y, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True, duration=MAX_SECONDS)
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
    return bpm_from_beats(list(beats), float(np.atleast_1d(tempo)[0]))


def bpm_from_beats(beats: Sequence[float], rough_bpm: float) -> int | None:
    """Tempo fitted across all the beat times.

    librosa's own tempo comes in coarse steps (117 or 123, never 120). Here each beat gets a
    beat number, counted with the rough tempo so a skipped beat adds two and a stray extra
    beat is dropped, and a least-squares line through (number, time) gives the exact period.
    """
    if len(beats) >= 8 and rough_bpm > 0:
        period = 60 / rough_bpm
        times, numbers = [beats[0]], [0]
        for t in beats[1:]:
            steps = round((t - times[-1]) / period)
            if steps >= 1:
                times.append(t)
                numbers.append(numbers[-1] + steps)
        n = len(times)
        mean_n, mean_t = sum(numbers) / n, sum(times) / n
        spread = sum((k - mean_n) ** 2 for k in numbers)
        if spread > 0:
            slope = sum((k - mean_n) * (t - mean_t) for k, t in zip(numbers, times)) / spread
            if slope > 0:
                return round(60 / slope)
    return round(rough_bpm) if rough_bpm > 0 else None


def estimate_key(paths: Sequence[Path]) -> str:
    """Key such as "Am" or "F#" from the summed chroma of these files."""
    import librosa

    total = None
    for path in paths:
        y, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True, duration=MAX_SECONDS)
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr).mean(axis=1)
        total = chroma if total is None else total + chroma
    return key_from_chroma(list(total)) if total is not None else ""


def key_from_chroma(chroma: Sequence[float]) -> str:
    """The major or minor key whose profile best correlates with a 12-bin chroma (C first)."""
    import numpy as np

    vector = np.asarray(chroma, dtype=float)
    if vector.shape != (12,) or not np.any(vector > 0):
        return ""
    best_score, best_name = -2.0, ""
    for tonic in range(12):
        for profile, suffix in ((MAJOR_PROFILE, ""), (MINOR_PROFILE, "m")):
            rotated = np.roll(np.asarray(profile), tonic)
            score = float(np.corrcoef(vector, rotated)[0, 1])
            if score > best_score:
                best_score, best_name = score, f"{KEY_NAMES[tonic]}{suffix}"
    return best_name
