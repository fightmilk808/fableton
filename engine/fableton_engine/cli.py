"""fableton-engine: build a mix from a plan folder, step by step.

    fableton-engine sources MIX      bed and hook-source audio from the library's stems
    fableton-engine beats MIX        beat_this beats and downbeats            (extra: beats)
    fableton-engine grid MIX         fit bar grids, map energy per bar
    fableton-engine map MIX NAME     a record's bar map and its drops, bass and vocal runs
    fableton-engine words MIX        word times from the vocal stems          (extra: words)
    fableton-engine show MIX NAME    a record's words as lines, to pick hooks
    fableton-engine beds MIX         cut and stretch each bed to its zone tempo
    fableton-engine hooks MIX        cut the plan's hooks from vocal stems
    fableton-engine slices MIX       cut every hook into hits for 16-step parts
    fableton-engine holes MIX BED A B   weak beats in a prepared bed
    fableton-engine render MIX -r N  render a round
    fableton-engine measure MIX -r N levels, holes, energy and vocal levels of a round
    fableton-engine groove MIX -r N  chopped parts against the beds' drums (BED_LEAD)
    fableton-engine finish MIX -r N --out X.mp3 [--cover C.jpg]   mp3, tracklist and tags (extra: tag)
    fableton-engine prep MIX         sources, beats, grid, beds, hooks, slices in one go
"""
from __future__ import annotations

import argparse
import sys

from . import grid, measure, prep, render
from .project import Mix


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fableton-engine", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd")
    ap.add_argument("mix")
    ap.add_argument("names", nargs="*")
    ap.add_argument("-r", "--round", default="1")
    ap.add_argument("--out")
    ap.add_argument("--cover")
    ap.add_argument("--fade", type=float, default=12.0)
    a = ap.parse_args(argv)
    mix = Mix(a.mix)
    only = a.names or None
    c = a.cmd
    if c == "sources":
        prep.sources(mix, only)
    elif c == "beats":
        prep.beats(mix, only)
    elif c == "grid":
        prep.grids(mix, only)
    elif c == "map":
        for n in a.names:
            g = mix.load("grids.json")[n]
            print(f"== {n}  {g['bpm']:.2f} BPM, fit {g['fit_err_ms']:.1f} ms, downbeats {g['downbeat_agree']:.2f}  "
                  "bar:full/sub/drums/vox (4-bar means)")
            print(" ".join("%d:%.0f/%.0f/%.0f/%.0f" % (k + 1, sum(g["full"][k:k + 4]) / len(g["full"][k:k + 4]),
                                                      sum(g["low"][k:k + 4]) / len(g["low"][k:k + 4]),
                                                      sum(g["drums"][k:k + 4]) / len(g["drums"][k:k + 4]),
                                                      max(g["vox"][k:k + 4])) for k in range(0, len(g["bars"]), 4)))
            sec = grid.sections(g)
            print(f"   drops at bars {sec['drops']}")
            print(f"   bass on: {' '.join(f'{x}-{y}' for x, y in sec['bass_on'])}")
            print(f"   vocal runs: {' '.join(f'{x}-{y}' for x, y in sec['vocal_runs'])}")
    elif c == "words":
        from . import words

        words.transcribe(mix, only)
    elif c == "show":
        from . import words

        for n in a.names:
            words.show(mix, n)
    elif c == "beds":
        prep.beds(mix, only)
    elif c == "hooks":
        prep.hooks(mix, only)
    elif c == "slices":
        prep.slices(mix, only)
    elif c == "holes":
        bed, x, y = a.names
        measure.holes(mix, bed, int(x), int(y))
    elif c == "render":
        render.run(mix, a.round)
    elif c == "measure":
        measure.render(mix, a.round, a.fade)
    elif c == "groove":
        measure.groove(mix, a.round)
    elif c == "finish":
        from . import tag

        if not a.out:
            ap.error("finish needs --out FILE.mp3")
        tag.finish(mix, a.round, a.out, a.cover)
    elif c == "prep":
        prep.sources(mix)
        prep.beats(mix)
        prep.grids(mix)
        prep.beds(mix)
        if mix.plan.get("HOOKS"):
            prep.hooks(mix)
            prep.slices(mix)
    else:
        ap.error(f"unknown command {c!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
