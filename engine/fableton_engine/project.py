"""A mix is a folder with a plan, mix.py, and everything the engine derives from it.

    <mix>/mix.py                 the plan (see examples/mix.py)
    <mix>/src/<bed>.wav          each bed's source, summed from its stems (lag 0 against them)
    <mix>/beats/<bed>.json       beat_this beats and downbeats
    <mix>/grids.json             fitted bar grids with per-bar maps
    <mix>/prep/<bed>.wav         the bars the mix uses, stretched to the bed's zone tempo
    <mix>/prep/<bed>_drums.wav   its drum stem, the same cut and stretch
    <mix>/prep/grids.json        the stretched grids (bar numbers kept)
    <mix>/prep/fx/<hook>.wav     vocal hooks cut from stems, fx.json (anchors), slices.json (hits)
    <mix>/renders/r<N>.wav       a render round, with -bed.flac, -vox.flac, -report.txt and -segs.json

The plan names its beds and points at a Fableton library with REPO (or the FABLETON_REPO environment variable).
"""
from __future__ import annotations

import json
import os
import runpy
from pathlib import Path

from .library import Library

DEFAULTS = {
    "MASTER_LUFS": -10.0,          # loudness the mix is gained to before the limiter (lands near -11.5 LUFS after it)
    "CEILING_DB": -1.3,            # limiter ceiling; the render then trims to -1.18 dBTP if needed
    "SWEEP_CAP_HZ": 60,            # high-pass sweeps on outgoing beds stop here (thin the sub, keep the kick)
    "TARGET_LUFS_BED": -13.0,      # every bed is levelled to this before the mix
    "OVERLAP_BARS": 8,             # seamless join: incoming drums ride under the outgoing record for this many bars
    "RAMP_BARS": 8,                # tempo glide length (then RAMP_BARS more at the new tempo)
    "LEAD_DB_UNDER_BED": 4.0,      # nominal lead-vocal level against the local bed RMS
    "CHOP_DB_UNDER_LEAD": 4.5,     # chops sit 3-6 dB under the lead vocal
    "STUTTER_DB": -3.0,
    "MARGIN_BARS": (10, 4),        # bars kept before and after a bed's used range when it is cut and stretched
    "END_FADE_S": 2.5,
}


class Mix:
    def __init__(self, folder: str | os.PathLike):
        self.dir = Path(folder).expanduser().resolve()
        plan_path = self.dir / "mix.py"
        if not plan_path.exists():
            raise FileNotFoundError(f"no plan at {plan_path}")
        self.plan = runpy.run_path(str(plan_path))
        self.settings = {**DEFAULTS, **self.plan.get("SETTINGS", {})}
        self.title = self.plan.get("TITLE", self.dir.name)
        self.beds: dict = self.plan.get("BEDS", {})
        repo = os.environ.get("FABLETON_REPO") or self.plan.get("REPO")
        self._repo = repo
        self._lib = None
        for d in ("src", "beats", "prep/fx", "renders"):
            (self.dir / d).mkdir(parents=True, exist_ok=True)

    # ---------- library ----------
    @property
    def lib(self) -> Library:
        if self._lib is None:
            if not self._repo:
                raise RuntimeError("set REPO in mix.py or FABLETON_REPO to the Fableton checkout that holds the library")
            self._lib = Library(self._repo)
        return self._lib

    def track_id(self, bed_or_id) -> int:
        if isinstance(bed_or_id, int):
            return bed_or_id
        if bed_or_id in self.beds:
            return int(self.beds[bed_or_id]["track"])
        return int(self.plan.get("TRACKS", {})[bed_or_id])

    # ---------- paths ----------
    def p(self, *parts) -> str:
        return str(self.dir.joinpath(*parts))

    def src(self, bed: str) -> str:
        return self.p("src", f"{bed}.wav")

    def beats_json(self, name: str) -> str:
        return self.p("beats", f"{name}.json")

    def render_base(self, rnd) -> str:
        return self.p("renders", f"r{rnd}")

    # ---------- json state ----------
    def load(self, rel: str, default=None):
        f = self.dir / rel
        return json.load(open(f)) if f.exists() else ({} if default is None else default)

    def save(self, rel: str, obj) -> None:
        f = self.dir / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        json.dump(obj, open(f, "w"), indent=1)
