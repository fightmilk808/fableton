"""Phrase boundaries: every 8 bars from the first downbeat, plus energy jumps."""

from __future__ import annotations

import math

PHRASE_BARS = 8
JUMP_DB = 6.0


def phrase_boundaries(first_downbeat_s: float, bpm: float, duration_s: float, bar_rms: list[float]) -> list[float]:
    """Return sorted phrase start times in seconds.

    Args:
        first_downbeat_s: Time of the first musical downbeat.
        bpm: Tempo; 0 or less means no grid, giving a single boundary at 0.
        duration_s: Track length.
        bar_rms: RMS per bar starting at the first downbeat; a bar whose RMS rises more
            than 6 dB over the previous bar starts a phrase.
    """
    if bpm <= 0:
        return [0.0]
    bar = 60.0 / bpm * 4
    bounds: set[float] = set()
    t = first_downbeat_s
    while t < duration_s:
        bounds.add(round(t, 4))
        t += bar * PHRASE_BARS
    for i in range(1, len(bar_rms)):
        prev, cur = bar_rms[i - 1], bar_rms[i]
        if prev <= 0 or cur <= 0:
            continue
        if 20 * math.log10(cur / prev) > JUMP_DB:
            start = first_downbeat_s + i * bar
            if start < duration_s:
                bounds.add(round(start, 4))
    return sorted(bounds)
