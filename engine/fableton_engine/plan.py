"""Helpers for writing a mix plan (mix.py): hook options, 16-step motifs, pattern rows and fill grids."""
from __future__ import annotations

# 16-step motifs (one bar of 16ths). x hit, X accent, g ghost, s short, r 32nd roll, v reversed swell, - rest.
MOTIFS = {
    "a": "x--x--x---x-x---", "b": "x--x--x---x-----", "c": "x-x---x---x-----", "d": "x-x---x-x-x-----",
    "e": "--x---x---x---x-", "f": "--x---x---x-x---", "g": "x---x-s-s---x-s-", "h": "x-----x---------",
    "i": "x-----x-----x---", "j": "----x-------x---", "k": "----x-------x-x-", "l": "x-------x-g-----",
    "m": "x-------x---x-x-", "n": "------------x---", "o": "x--x---x--x-----", "p": "x--x---x--x---x-",
    "q": "x---x-x---x--x--", "r": "----X-------x---", "s": "x-s-x-s---s-x-s-", "t": "x---x---x---x---",
    "u": "--x--x--x--x--x-", "v": "x-x-x-x---------", "w": "------x-------x-",
}

SOUND, SHOUT = -6.0, -5.0  # hook levels (dB vs the bed's local level) for a sound and a shout


def hook(db: float = SOUND, **kw) -> dict:
    """Options for a phrase chop: placed where asked, faded in 40 ms and out 150 ms, `db` against the bed.
    Add src_bpm=<the record's tempo> to stretch a sung or rapped line onto the bed; leave it out for a spoken line."""
    return {"fin": 0.04, "fout": 0.15, "db": db, **kw}


def pattern(bed: str, b0: int, b1: int, hook_name: str, m1: str, m2: str, order, under: float, swing: float, mutation):
    """One PATTERNS row: `hook_name`'s hits as a 1-2 bar motif over bed bars b0..b1, `under` dB under the bed,
    swing 0.5 (straight) to ~0.58, mutation on each 4-bar phrase's last beat: stutter, drop, rev, push or None."""
    return (bed, b0, b1, hook_name, [MOTIFS.get(m1, m1), MOTIFS.get(m2, m2)], list(order), under, swing, mutation)


def fills_every(a: int, b: int, step: int = 8) -> list[tuple[int, int]]:
    """Rising grain fills on beat 4 at the end of every `step`-bar phrase of bars a..b (not in the last 8 bars)."""
    return [(bar, 4) for bar in range(a + 3, b - 8, step)]
