"""`fableton set ...`: check, precut, play, bounce, map and grid."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from fableton.config import load_settings
from fableton.sets.plan import compile_plan, load_plan, print_check


def add_parser(sub) -> None:
    p = sub.add_parser("set", help="Scripted sets: compile, pre-cut, play and analyse a plan")
    s = p.add_subparsers(dest="set_cmd", required=True)
    for name, text in (("check", "Compile a plan and list every load, move and launch"), ("precut", "Cut every slice the plan needs"), ("play", "Play the plan through Live"), ("bounce", "Rebuild the plan offline for analysis")):
        q = s.add_parser(name, help=text)
        q.add_argument("plan", help="Path to the plan .py")
        if name == "play":
            q.add_argument("--dry", action="store_true", help="No Live, no network: simulate the clock")
            q.add_argument("--speed", type=float, default=30.0, help="Clock speed in dry mode")
        if name == "precut":
            q.add_argument("--force", type=int, nargs="*", default=[], help="Track ids whose slices are re-cut even if cached")
        if name == "bounce":
            q.add_argument("out", help="Output folder")
    q = s.add_parser("map", help="Per-phrase stem energy for tracks with stems")
    q.add_argument("out", help="Where to write the JSON")
    q.add_argument("tracks", type=int, nargs="*", help="Track ids (default: every track with stems)")
    q = s.add_parser("grid", help="How far each track's drums sit from its beat grid")
    q.add_argument("tracks", type=int, nargs="+", help="Track ids")


def run(args) -> int:
    settings = load_settings()
    cmd = args.set_cmd
    if cmd in ("check", "precut", "play", "bounce"):
        plan = load_plan(args.plan)
    if cmd == "check":
        try:
            print_check(plan)
        except ValueError as e:
            print(str(e), file=sys.stderr)
            return 2
        return 0
    if cmd == "precut":
        from fableton.sets.precut import precut

        try:
            compile_plan(plan)
            made, reused = precut(plan, settings.db_path, set(args.force))
        except (ValueError, RuntimeError) as e:
            print(str(e), file=sys.stderr)
            return 2
        print(f"cut {made} slices, reused {reused}")
        return 0
    if cmd == "play":
        from fableton.sets.perform import play

        try:
            compile_plan(plan)
        except ValueError as e:
            print(str(e), file=sys.stderr)
            return 2
        return play(plan, settings.data_dir, settings.port, dry=args.dry, speed=args.speed)
    if cmd == "bounce":
        from fableton.sets.bounce import bounce

        info = bounce(plan, settings.db_path, Path(args.out))
        print(f"wrote {args.out}: {info['seconds']} s, peak {info['peak_dbfs']} dBFS (offline rebuild)")
        return 0
    if cmd == "map":
        from fableton.sets.trackmap import track_maps

        track_maps(settings.db_path, Path(args.out), set(args.tracks))
        return 0
    if cmd == "grid":
        from fableton.sets.gridcheck import grid_offsets

        grid_offsets(settings.db_path, args.tracks)
        return 0
    raise argparse.ArgumentTypeError(cmd)
