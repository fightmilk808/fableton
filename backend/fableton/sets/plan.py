"""Cue sheets and their compilation into per-window launches, loads and timed moves.

A plan module defines:

    TEMPO0 = 92                      # session tempo at the start
    BPM = {track_id: bpm, ...}       # tempo of every track used (the track maps carry it)
    APPEARANCES = [dict(name=..., deck=0..7, track=id, start=window, phrases=[...],
                        stems="VDBO", vol=0.85, pitch=0, thin=False, stop=True, events=[...]), ...]
    EVENTS = [(window, beat, "tempo", bpm), ...]       # optional global moves
    RECORD = True                    # optional: record Live's output on the Resample track
    KEEP_POSITION = True             # optional: do not rewind Live before starting
    LOAD_SECONDS = 2.3               # optional: how long one deck load takes on this machine

`phrases` lists the track's phrase indexes (from `fableton set map`), one per 8-bar window;
an entry may also be `(index, 16)`, which plays a 16-bar section straight through and occupies
two windows. Longer sections are written as consecutive 16-bar entries: Live imports files past
about a minute as unwarped long samples, so 32 bars and up cannot be loaded as one clip. `stems` names the stems that are on: a letter
for Vocals, Drums, Bass, Other, or "-" for off. `events` are `(window_offset, beat, kind,
value)` with kind "stems", "vol", or "macro" (value `(macro name, 0..127)` on the deck bus's
rack: Filter Freq, Filter Reso, X Over Freq, Delay, Repeat Factor, Repeat Chance, Rack Dry/Wet). `thin` mutes bass then drums for the last two bars before
the appearance ends (`thin=24.0` sets the beat).

A raw sample (no stems, no grid) is an appearance with `file` instead of `track` and
`phrases`, plus `windows` (how many 8-bar windows it occupies). It is placed unwarped on the
deck's Vocals track and fired once at `start`; use `stems="V---"`. `ARRANGE = True` turns
Live's Arrangement Record on for the run, so the set lands in the Arrangement as clips.
"""

from __future__ import annotations

import importlib.util
import math
from collections import defaultdict
from pathlib import Path
from types import ModuleType

PHRASE = 32  # beats in an 8-bar window
ROWS = 8
PREP_BEAT = 29.5  # a deck's stems and fader are set here in the window before it launches
DEFAULT_LOAD_SECONDS = 4.5
STEM_LETTERS = "VDBO"


def load_plan(path: str | Path) -> ModuleType:
    """Import a plan file as a module."""
    spec = importlib.util.spec_from_file_location("setplan", str(path))
    plan = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plan)
    return plan


def mask_of(s: str) -> list[bool]:
    """'VD-O' -> muted flags [False, False, True, False] in V D B O order."""
    if len(s) != 4:
        raise ValueError(f"stems must be four characters, got {s!r}")
    return [ch == "-" for ch in s]


def entry(ph) -> tuple[int, int]:
    """A phrases entry as (phrase index, bars)."""
    if isinstance(ph, tuple):
        idx, bars = ph
        if bars not in (8, 16):
            raise ValueError(f"bars must be 8 or 16, got {bars}: Live imports longer files as unwarped long samples")
        return int(idx), int(bars)
    return int(ph), 8


def tempo_fn(plan):
    """Session tempo as a function of (fractional) window position."""
    changes = sorted((p + beat / PHRASE, v) for p, beat, kind, v in getattr(plan, "EVENTS", []) if kind == "tempo")

    def at(w: float) -> float:
        t = plan.TEMPO0
        for pos, v in changes:
            if pos <= w:
                t = v
        return t

    return at


def compile_plan(plan) -> dict:
    """Turn appearances into per-window loads, launches and timed actions.

    Returns a dict with `launches` (boundary -> actions sent during the window before),
    `timed` (window -> [(beat, action)]), `setup` (before transport), `loads` (window ->
    load dicts), `last` (number of windows), `tempo_at` and `load_s`.

    Raises:
        ValueError: a deck is double-booked, an appearance needs more than eight rows,
            or a load cannot be scheduled in time at a tempo Live would import correctly.
    """
    apps = sorted(plan.APPEARANCES, key=lambda a: (a["start"], a["deck"]))
    tempo_at = tempo_fn(plan)
    load_s = getattr(plan, "LOAD_SECONDS", DEFAULT_LOAD_SECONDS)
    launches: dict[int, list] = defaultdict(list)
    timed: dict[int, list] = defaultdict(list)
    setup: list = []
    loads: list[dict] = []
    active: dict[tuple[int, int], set[int]] = defaultdict(set)
    row_ptr: dict[int, int] = defaultdict(int)
    deck_end: dict[int, int] = {}
    last = 0

    for a in apps:
        deck, start = a["deck"], a["start"]
        if "file" in a:
            seq = [(0, 8)] * int(a.get("windows", 1))  # one row, fired once, left to play
        else:
            seq = [entry(ph) for ph in a["phrases"]]
        length = sum(bars // 8 for _, bars in seq)
        end = start + length
        last = max(last, end)
        if deck in deck_end and deck_end[deck] > start:
            raise ValueError(f"{a['name']}: deck {deck + 1} is still busy until window {deck_end[deck]}")
        deck_end[deck] = end
        rows: dict[tuple[int, int], int] = {}
        for key in seq:
            if key not in rows:
                if len(rows) >= ROWS:
                    raise ValueError(f"{a['name']}: more than {ROWS} different phrases")
                rows[key] = row_ptr[deck] % ROWS
                row_ptr[deck] += 1
        first_use: dict[tuple[int, int], int] = {}
        w = start
        prev = None
        for key in seq:
            idx, bars = key
            first_use.setdefault(key, w)
            for x in range(bars // 8):
                active[(deck, rows[key])].add(w + x)
            if key != prev:
                launches[w].append(("fire", deck, rows[key], a["name"], idx))
            prev = key
            w += bars // 8
        for key, q in first_use.items():
            idx, bars = key
            if "file" in a:
                loads.append({"deck": deck, "row": rows[key], "file": str(a["file"]), "phrase": 0, "bars": 8, "need": q, "name": a["name"], "pitch": 0})
            else:
                loads.append({"deck": deck, "row": rows[key], "track": a["track"], "phrase": idx, "bars": bars, "need": q, "name": a["name"], "pitch": int(a.get("pitch", 0))})
        # Stems and fader are set in the last beats of the window before the appearance starts,
        # after any thin-out of whatever played on this deck until then, so a deck used back to
        # back launches with the stems its new appearance asked for.
        prep_w = start - 1
        prep = setup if prep_w < 0 else None
        for stem, muted in enumerate(mask_of(a.get("stems", "VDBO"))):
            act = ("stem", deck, stem, muted)
            (prep.append(act) if prep is not None else timed[prep_w].append((PREP_BEAT, act)))
        act = ("vol", deck, a.get("vol", 0.72))
        (prep.append(act) if prep is not None else timed[prep_w].append((PREP_BEAT, act)))
        if a.get("stop", True):
            launches[end].append(("stop", deck, rows[seq[-1]], a["name"]))
        for rel, beat, kind, val in a.get("events", []):
            if kind == "stems":
                for stem, muted in enumerate(mask_of(val)):
                    timed[start + rel].append((beat, ("stem", deck, stem, muted)))
            elif kind == "vol":
                timed[start + rel].append((beat, ("vol", deck, val)))
            elif kind == "macro":
                name, value = val
                timed[start + rel].append((beat, ("macro", deck, str(name), float(value))))
            else:
                raise ValueError(f"{a['name']}: unknown event kind {kind!r}")
        if a.get("thin"):
            at = float(a["thin"] if a["thin"] is not True else 24.0)
            timed[end - 1].append((at - 0.5, ("stem", deck, 2, True)))
            timed[end - 1].append((at + 0.5, ("stem", deck, 1, True)))

    for p, beat, kind, val in getattr(plan, "EVENTS", []):
        timed[p].append((beat, (kind, val)))

    sched: dict[int, list] = defaultdict(list)
    for ld in sorted(loads, key=lambda d: d["need"]):
        deadline = ld["need"] - 2
        w = deadline
        placed = False
        bpm = plan.BPM[ld["track"]] if "track" in ld else None
        while w >= deadline - 12:
            secs = PHRASE * 60.0 / tempo_at(max(w, 0))
            cap = max(1, int((secs - 5.0) // load_s)) if w >= 0 else 999
            if sum(1 for ep, _, kind, _ in getattr(plan, "EVENTS", []) if kind == "tempo" and ep == w) >= 3:
                cap = 0
            busy = any(x in active[(ld["deck"], ld["row"])] for x in (w, w + 1) if x < ld["need"])
            in_range = bpm is None or 0.78 * bpm < tempo_at(max(w, 0)) < 1.45 * bpm  # Live picks the clip length from the session tempo
            if len(sched[w]) < cap and not busy and in_range:
                sched[w].append(ld)
                placed = True
                break
            w -= 1
        if not placed:
            raise ValueError(f"cannot schedule load for {ld['name']} phrase {ld['phrase']} (rows busy, no room, or tempo out of range for a {bpm} BPM track)")
        ld["window"] = w
    return {"launches": launches, "timed": timed, "setup": setup, "loads": sched, "last": last, "tempo_at": tempo_at, "load_s": load_s}


def describe(act: tuple) -> str:
    kind = act[0]
    if kind == "fire":
        return f"FIRE  deck {act[1] + 1} row {act[2] + 1}  {act[3]} (phrase {act[4]})"
    if kind == "stop":
        return f"STOP  deck {act[1] + 1}  {act[3]}"
    if kind == "stem":
        return f"{'mute' if act[3] else 'open'}  deck {act[1] + 1} {STEM_LETTERS[act[2]]}"
    if kind == "load":
        return f"load  deck {act[1] + 1} row {act[2] + 1}  track {act[3]} phrase {act[4]}"
    if kind == "macro":
        return f"macro deck {act[1] + 1} {act[2]} = {act[3]:.0f}"
    return f"{kind}  {act[1:]}"


def seconds(plan) -> float:
    """How long the compiled plan runs."""
    c = compile_plan(plan)
    return sum(PHRASE * 60.0 / c["tempo_at"](w) for w in range(c["last"]))


def print_check(plan) -> None:
    c = compile_plan(plan)
    for w in sorted(set(c["loads"]) | set(c["launches"]) | set(c["timed"])):
        print(f"window {w:>3} @ {c['tempo_at'](max(w, 0)):.0f}:")
        for ld in c["loads"].get(w, []):
            bars = "" if ld["bars"] == 8 else f" ({ld['bars']} bars)"
            print(f"      load   deck {ld['deck'] + 1} row {ld['row'] + 1}  {ld['name']} ph {ld['phrase']}{bars} (needed at {ld['need']})")
        for b, act in sorted(c["timed"].get(w, []), key=lambda x: x[0]):
            print(f"      @{b:<4} {describe(act)}")
        for act in c["launches"].get(w, []):
            print(f"      ->     {describe(act)}")
    print(f"{c['last']} windows, about {math.ceil(seconds(plan) / 60)} min, {sum(len(v) for v in c['loads'].values())} loads")
