"""Where the mix scripts find things. Every path can be set from the environment.

FABLETON_REPO   the Fableton checkout (default: the repo this skill sits in, or the current folder)
FABLETON_WORK   build folders for videos (default: ~/.cache/fableton-mix)
FABLETON_MOVIES where finished videos go (default: ~/Movies)
FABLETON_MIXES  finished mix mp3s, read by reuse_check.py (default: ~/Music/Mixes)
MIX_ARTIST      artist tag and panel brand on mixes and videos (default: Fableton)
EXCLUDE_ARTISTS comma-separated artists the pickers never choose (default: none)
"""
from __future__ import annotations

import os
from pathlib import Path

_HERE = Path(__file__).resolve()


def _default_repo() -> Path:
    for p in _HERE.parents:
        if (p / "backend" / "fableton").is_dir():
            return p
    return Path.cwd()


REPO = Path(os.environ.get("FABLETON_REPO") or _default_repo()).expanduser()
DATA = REPO / "data"
DB = DATA / "fableton.db"
WORK = Path(os.environ.get("FABLETON_WORK") or "~/.cache/fableton-mix").expanduser()
MOVIES = Path(os.environ.get("FABLETON_MOVIES") or "~/Movies").expanduser()
MIXES = Path(os.environ.get("FABLETON_MIXES") or "~/Music/Mixes").expanduser()
ARTIST = os.environ.get("MIX_ARTIST") or "Fableton"
EXCLUDE_ARTISTS = [a.strip().lower() for a in (os.environ.get("EXCLUDE_ARTISTS") or "").split(",") if a.strip()]


def phrases(t) -> list[float]:
    """A track's 8-bar phrase starts (s) from the library. Exits with a clear message when the track has none: run
    Analyze on it in the app (a track can be separated without being phrase-analysed)."""
    import json
    import sys

    if not t["phrase_s"]:
        sys.exit(f"track {t['id']} ({t['title']}) has no phrase analysis: run Analyze on it in the app first")
    return json.loads(t["phrase_s"])
