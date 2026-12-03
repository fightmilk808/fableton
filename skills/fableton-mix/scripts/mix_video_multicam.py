"""Multi-camera video for a mix: straight cuts between a folder of shots on the mix's bar lines, with the tracklist panel.

Made for a set of AI-generated shots of one DJ in one room: cut between them like a live set.
Cuts land on bar lines from the mix's own beats (mix_video_headbob.analyse / beat_grid), hold 1 to 4 bars depending
on loudness (short in the drops, long in quiet passages), and there is always a cut on a track change. Shots play
forward only (a reversed loop would run his hands backwards); each use of a shot starts where its last use ended, so
a shot that comes back shows a different part. Two shots of the same "angle" (set with --families) never follow each
other when another angle can be used. The picture moves right so the panel's big titles clear the performer, the same
as the head-bob video.

usage: python mix_video_multicam.py MIX.mp3 --shots DIR [--out MP4] [--test START DUR]
           [--families "a:clip1.mp4,clip9.mp4;b:clip5.mp4"] [--seed 1] [--no-panel] [--force]
  writes $FABLETON_MOVIES/<mp3 name> (multicam).mp4; build in $FABLETON_WORK/multicam/<slug>/ (segments are kept between runs).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from fabpaths import ARTIST, MOVIES, WORK as _WORK  # noqa: E402

HERE = Path(__file__).resolve().parent
WORK = _WORK / "multicam"
W, H, FPS = 1280, 720, 24
SHIFT, FEATHER = 140, 90
SEG_ENC = ["-c:v", "h264_videotoolbox", "-b:v", "16M", "-maxrate", "24M", "-bufsize", "32M", "-g", "12", "-pix_fmt", "yuv420p"]
OUT_ENC = ["-c:v", "h264_videotoolbox", "-b:v", "5M", "-maxrate", "8M", "-bufsize", "10M", "-profile:v", "high",
           "-pix_fmt", "yuv420p", "-g", str(2 * FPS)]


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def duration(p: Path) -> float:
    return float(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "format=duration",
                                 "-of", "csv=p=0", str(p)], capture_output=True, text=True, check=True).stdout)


# ---------------------------------------------------------------- cut list


def bar_starts(grid: np.ndarray, track_times: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Bar-line times from the beat grid, phased so track starts sit as close to a bar line as possible."""
    best = min(range(4), key=lambda o: sum(min(abs(grid[o::4] - t)) for t in track_times))
    bars = grid[best::4]
    return bars, np.array([bars[np.argmin(np.abs(bars - t))] for t in track_times])


def loudness_per_bar(bars: np.ndarray, rms_t, rms) -> np.ndarray:
    """0 (quiet) .. 1 (loud) per bar, from percentiles of the mix's own RMS."""
    db = 20 * np.log10(np.maximum(np.asarray(rms), 1e-5))
    rt = np.asarray(rms_t)
    per = np.array([db[(rt >= a) & (rt < b)].mean() if ((rt >= a) & (rt < b)).any() else -100.0
                    for a, b in zip(bars[:-1], bars[1:])])
    lo, hi = np.percentile(per, 10), np.percentile(per, 90)
    return np.clip((per - lo) / max(hi - lo, 1e-6), 0, 1)


def plan_cuts(bars: np.ndarray, loud: np.ndarray, forced: set, end: float, rng: random.Random) -> list[tuple[float, float]]:
    """(start, end) of each held shot. Holds are 1-4 bars, shorter when loud, and break at forced bar lines."""
    cuts, i, n = [], 0, len(bars) - 1
    while i < n:
        L = loud[i]
        choices = [1, 1, 2] if L > 0.75 else [2, 2, 4] if L > 0.4 else [2, 4, 4]
        hold = rng.choice(choices)
        j = i + 1
        while j < i + hold and j < n and bars[j] not in forced:
            j += 1
        cuts.append((float(bars[i]), float(bars[j]) if j < len(bars) else end))
        i = j
    if cuts and cuts[-1][1] < end:
        cuts.append((cuts[-1][1], end))
    return cuts


def assign_shots(cuts: list[tuple[float, float]], shots: list[dict], rng: random.Random, bars: np.ndarray) -> list[dict]:
    """Give every cut a shot and an in-point; forward play only, never the same shot (or angle, if avoidable) twice.

    A hold that only the previous shot is long enough for is split at the bar line nearest its middle."""
    plan, prev = [], None
    todo = list(reversed(cuts))
    while todo:
        a, b = todo.pop()
        need = b - a + 0.05
        ok = [s for s in shots if s["dur"] >= need and s is not prev]
        inside = bars[(bars > a + 1) & (bars < b - 1)]
        if not ok and len(inside):
            mid = float(inside[np.argmin(np.abs(inside - (a + b) / 2))])
            todo += [(mid, b), (a, mid)]
            continue
        if not ok:
            ok = [max(shots, key=lambda s: s["dur"])]
        other = [s for s in ok if prev is None or s["fam"] != prev["fam"]]
        pool = other or ok
        weights = [s["dur"] for s in pool]                 # longer shots carry more of the mix
        s = rng.choices(pool, weights)[0]
        if s["cursor"] + need > s["dur"]:
            s["cursor"] = rng.uniform(0, max(s["dur"] - need, 0)) * 0.3
        plan.append({"t0": a, "t1": b, "shot": s["path"], "in": round(s["cursor"], 3)})
        s["cursor"] += (b - a) + 0.5                       # skip half a second so a rejoin isn't a jump cut
        prev = s
    return plan


# ---------------------------------------------------------------- render


def cut_segment(shot: Path, start: float, frames: int, dest: Path) -> None:
    if dest.exists():
        return
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-i", str(shot), "-an",
                    "-vf", f"fps={FPS},scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1",
                    "-frames:v", str(frames), *SEG_ENC, str(dest)], check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mp3", type=Path)
    ap.add_argument("--shots", type=Path, required=True, help="folder of mp4 shots (or one file per --shots)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--families", default="", help='"a:x.mp4,y.mp4;b:z.mp4": shots of one angle never follow each other')
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--test", type=float, nargs=2, metavar=("START", "DUR"))
    ap.add_argument("--no-panel", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    hb, mv, mm = load("mix_video_headbob"), load("mix_video"), load("mixtags")

    mp3 = a.mp3.expanduser().resolve()
    work = WORK / mm.slug(mp3.stem)
    (work / "seg").mkdir(parents=True, exist_ok=True)
    out = (a.out or MOVIES / f"{mp3.stem} (multicam).mp4").expanduser()
    if a.test:
        out = work / f"test-{a.test[0]:g}-{a.test[1]:g}.mp4"
    elif out.exists() and not a.force:
        sys.exit(f"{out} exists; pass --force to overwrite it")

    fam = {}
    for part in filter(None, a.families.split(";")):
        name, files = part.split(":", 1)
        for f in files.split(","):
            fam[f.strip()] = name.strip()
    files = sorted(a.shots.expanduser().glob("*.mp4")) if a.shots.expanduser().is_dir() else [a.shots.expanduser()]
    shots = [{"path": p.resolve(), "dur": duration(p) - 0.05, "fam": fam.get(p.name, p.name), "cursor": 0.0} for p in files]
    if not shots:
        sys.exit(f"no .mp4 in {a.shots}")

    d = hb.analyse(mp3, (hb.WORK / mm.slug(mp3.stem) / "beats.json") if (hb.WORK / mm.slug(mp3.stem)).exists() else work / "beats.json")
    grid = hb.beat_grid(d["beats"])
    head, sub, rows = hb.tracklist(mp3)
    end = d["duration"]
    bars, snapped = bar_starts(grid, [float(t) for t, _ in rows[1:]])
    loud = loudness_per_bar(bars, d["rms_t"], d["rms"])
    rng = random.Random(a.seed)
    cuts = plan_cuts(bars, loud, set(snapped.tolist()), end, rng)
    if cuts[0][0] > 0:
        cuts.insert(0, (0.0, cuts[0][0]))
    plan = assign_shots(cuts, shots, rng, bars)
    (work / "plan.json").write_text(json.dumps(plan, indent=1, default=str))
    print(f"{mp3.name}: {end / 60:.1f} min, {len(bars)} bars, {len(plan)} cuts over {len(shots)} shots, "
          f"holds {np.mean([p['t1'] - p['t0'] for p in plan]):.1f} s avg", flush=True)

    t0, dur = a.test if a.test else (0.0, end)
    t1 = min(t0 + dur, end)
    segs = []
    for k, p in enumerate(plan):
        s0, s1 = max(p["t0"], t0), min(p["t1"], t1)
        if s1 <= s0:
            continue
        f0, f1 = round(s0 * FPS), round(s1 * FPS)
        if f1 <= f0:
            continue
        dest = work / "seg" / f"{k:03d}_{f0}_{f1}.mp4"
        segs.append((Path(p["shot"]), p["in"] + (s0 - p["t0"]), f1 - f0, dest))
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda s: cut_segment(*s), segs))
    (work / "segs.txt").write_text("".join(f"file {mv.concat_quote(s[3])}\n" for s in segs))
    nframes = sum(s[2] for s in segs)

    inputs = ["-f", "concat", "-safe", "0", "-i", str(work / "segs.txt")]
    graph = "[0:v]setpts=PTS-STARTPTS[v0];"
    if a.no_panel:
        graph += "[v0]format=yuv420p[v]"
    else:
        files_, starts_, _ = hb.panel_states(head, sub, rows, work, end)
        lines, last = [], files_[0]
        for f, s0, s1 in zip(files_, starts_, starts_[1:] + [end]):   # clipped to the slice; no -ss on an image list
            a0, a1 = max(s0, t0), min(s1, t1)
            if a1 > a0:
                lines.append(f"file {mv.concat_quote(f)}\nduration {a1 - a0:.6f}\n")
                last = f
        lines.append(f"file {mv.concat_quote(last)}\n")
        (work / "overlay.txt").write_text("".join(lines))
        fw = W - SHIFT
        ramp = np.clip(np.arange(fw) / FEATHER, 0, 1) ** 1.5
        Image.fromarray(np.tile((ramp * 255).astype(np.uint8), (H, 1)), "L").save(work / "feather.png")
        inputs += ["-f", "concat", "-safe", "0", "-i", str(work / "overlay.txt"),
                   "-loop", "1", "-i", str(work / "feather.png")]
        graph += (f"[v0]split=2[p][q];[q]boxblur=40:2,eq=brightness=-0.06[bg];"
                  f"[p]crop={fw}:{H}:0:0,format=rgba[fg];[2:v]format=gray[m];[fg][m]alphamerge[fgm];"
                  f"[bg][fgm]overlay={SHIFT}:0[pic];[1:v]format=rgba[ovl];"
                  f"[pic][ovl]overlay=0:0:format=auto:eof_action=repeat,format=yuv420p[v]")
    ai = 3 if not a.no_panel else 1
    cmd = ["ffmpeg", "-hide_banner", "-v", "warning", "-y", *inputs,
           "-ss", f"{t0:.3f}", "-t", f"{nframes / FPS:.3f}", "-i", str(mp3),
           "-filter_complex", graph, "-map", "[v]", "-map", f"{ai}:a", "-c:a", "aac", "-b:a", "320k",
           *OUT_ENC, "-r", str(FPS), "-frames:v", str(nframes), "-map_chapters", "-1",
           "-movflags", "+faststart", "-metadata", f"title={head}", "-metadata", f"artist={ARTIST}", str(out)]
    (work / "cmd.txt").write_text(" ".join(map(str, cmd)) + "\n")
    print(f"rendering {out} ({nframes / FPS:.1f} s, {len(segs)} segments)", flush=True)
    subprocess.run(cmd, check=True)
    yt = "".join(f"{hb.stamp(t, youtube=True)} {n}\n" for t, n in rows)
    (work / "timestamps.txt").write_text(yt)
    print(f"done: {out}\nYouTube timestamps:\n{yt}", end="")


if __name__ == "__main__":
    main()
