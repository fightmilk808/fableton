"""Assemble the Live Trip VJ page: template.html + the trip shaders, palettes and show files from the fableton-mix skill.

usage: python build_vj.py [--out index.html]
The shaders are copied verbatim (the #version line swapped for a GLSL ES 3.00 preamble), so a world that renders
offline with mix_video_trip.py renders the same here.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKILL = HERE.parents[2]
TRIP = SKILL / "references/trip"
PREAMBLE = "#version 300 es\nprecision highp float;\nprecision highp int;\nprecision highp sampler2D;\n"


def es(src: str) -> str:
    lines = src.splitlines()
    if lines and lines[0].startswith("#version"):
        lines = lines[1:]
    return "\n".join(lines) + "\n"


def palettes() -> dict:
    import sys
    sys.path.insert(0, str(SKILL / "scripts"))  # mix_video_trip imports fabpaths from there
    spec = importlib.util.spec_from_file_location("mix_video_trip", SKILL / "scripts/mix_video_trip.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PALETTES


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "index.html"))
    a = ap.parse_args()
    common = PREAMBLE + es((TRIP / "common.glsl").read_text())
    worlds = {p.stem: es(p.read_text()) for p in sorted((TRIP / "worlds").glob("*.glsl"))}
    passes = {n: es((TRIP / f"{n}.glsl").read_text()) for n in ("post", "trans")}
    shows = {p.stem: json.loads(p.read_text()) for p in sorted((TRIP / "shows").glob("*.json"))}
    bundle = {"common": common, "worlds": worlds, "passes": passes, "palettes": palettes(), "shows": shows}
    html = (HERE / "template.html").read_text()
    marker = "/*__BUNDLE__*/"
    assert marker in html, "template.html lost its bundle marker"
    out = html.replace(marker, json.dumps(bundle).replace("</", "<\\/"))
    Path(a.out).write_text(out)
    print(f"wrote {a.out}: {len(worlds)} worlds, {len(bundle['palettes'])} palettes, {len(shows)} shows, {len(out) // 1024} KB")


if __name__ == "__main__":
    main()
