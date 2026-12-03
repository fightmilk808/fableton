"""Camelot wheel helpers shared by analysis, matching and the UI."""

from __future__ import annotations

import re

PITCH_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
# Camelot number for each tonic pitch class, major (B) and minor (A).
_MAJOR_NUMBER = {0: 8, 1: 3, 2: 10, 3: 5, 4: 12, 5: 7, 6: 2, 7: 9, 8: 4, 9: 11, 10: 6, 11: 1}
_MINOR_NUMBER = {0: 5, 1: 12, 2: 7, 3: 2, 4: 9, 5: 4, 6: 11, 7: 6, 8: 1, 9: 8, 10: 3, 11: 10}
_CAMELOT = re.compile(r"^(1[0-2]|[1-9])([AB])$")


def camelot_of(tonic: int, mode: str) -> tuple[str, str]:
    """Return (key name, Camelot code) for a pitch class 0-11 and 'major' or 'minor'."""
    tonic %= 12
    if mode == "major":
        return f"{PITCH_NAMES[tonic]} major", f"{_MAJOR_NUMBER[tonic]}B"
    return f"{PITCH_NAMES[tonic]} minor", f"{_MINOR_NUMBER[tonic]}A"


def compatible(camelot: str | None) -> list[str]:
    """Harmonic neighbours: same key, one step down, one step up, relative major/minor."""
    if not camelot:
        return []
    m = _CAMELOT.match(camelot.strip().upper())
    if not m:
        return []
    n, letter = int(m.group(1)), m.group(2)
    down = 12 if n == 1 else n - 1
    up = 1 if n == 12 else n + 1
    other = "B" if letter == "A" else "A"
    return [f"{n}{letter}", f"{down}{letter}", f"{up}{letter}", f"{n}{other}"]


def fold_bpm(bpm: float, target: float = 128.0) -> float:
    """Halve or double `bpm` until it is the candidate nearest `target`."""
    if bpm <= 0:
        return bpm
    best = bpm
    for cand in (bpm / 4, bpm / 2, bpm, bpm * 2, bpm * 4):
        if abs(cand - target) < abs(best - target):
            best = cand
    return best
