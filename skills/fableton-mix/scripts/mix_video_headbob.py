"""Head-bob video for a mix: the guy in the red chair nodding on every beat of the mix, with mix_video.py's tracklist panel.

Any mix can get one. The picture is one still of a seated person (yours: --image, with its head ellipse in --head) with the head warped: it
drops on each beat and the face foreshortens a little, plus a slow side sway and a small shoulder bounce. Beats come
from librosa on the mix itself, smoothed over +-4 beats, so tempo drift and phase shifts between songs are followed;
nod size follows loudness (small in quiet passages, full in drops, still in silence). The panel lists the synced-lyrics
tracklist with consecutive entries of the same song merged; the picture moves right so the big title clears his face.

usage: python mix_video_headbob.py MIX.mp3 [--out MP4] [--no-panel] [--test START DUR] [--force]
       python mix_video_headbob.py --loop 90 [--beats 16] [--out MP4]   # silent seamless loop
  writes $FABLETON_MOVIES/<mp3 name> (head bob).mp4, prints YouTube timestamps, keeps its build in $FABLETON_WORK/headbob/<slug>/.
  About 1.5x the mix's length to render on an idle Mac (8 min for 5.5 min), slower while other renders run.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scipy.ndimage import map_coordinates
from fabpaths import ARTIST, MOVIES, WORK as _WORK  # noqa: E402

HERE = Path(__file__).resolve().parent
# The still and its head ellipse come from the environment so worker processes see them too (--image / --head set them).
BASE = Path(os.environ.get("HEADBOB_IMAGE") or HERE.parent / "references/headbob/base.png").expanduser()
WORK = _WORK / "headbob"
W, H, FPS = 1280, 720, 24
HEAD = tuple(int(v) for v in (os.environ.get("HEADBOB_HEAD") or "652,172,130,172").split(","))  # cx, cy, rx, ry in the 1280x720 frame
AMP, SWAY, BODY, GAMMA = 14.0, 2.5, 3.0, 1.6   # forehead travel px, side sway px, torso px, >1 = snappier hit
ACCENT = (1.0, 0.82, 0.94, 0.8)      # nod size by beat within a bar of four
SHIFT, FEATHER = 140, 90             # with the panel: picture moved right, left edge feathered into a blurred fill
PANEL_X = 620                        # panel and its text stay left of this


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def weights() -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """Warp weights for the head (1 at the forehead, ~0.4 at the chin, 0 off the head) and torso, and their bbox."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy, rx, ry = HEAD
    r = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    head = (1 - smoothstep(0.92, 1.22, r)) * (1 - 0.62 * smoothstep(cy + 78, cy + 173, yy))
    head *= (1 - smoothstep(cy + 168, cy + 258, yy)) * smoothstep(-6, 30, yy)
    body = smoothstep(cy + 158, cy + 248, yy) * (1 - smoothstep(180, 420, np.abs(xx - cx)))
    ys, xs = np.nonzero((head > 1e-4) | (body > 1e-4))
    box = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1)
    sl = (slice(box[0], box[1]), slice(box[2], box[3]))
    return head[sl], body[sl], box


# ---------------------------------------------------------------- beats


def analyse(mp3: Path, cache: Path) -> dict:
    """Beat times and loudness of the mix, cached beside the build."""
    if cache.exists() and cache.stat().st_mtime > mp3.stat().st_mtime:
        return json.loads(cache.read_text())
    import librosa
    y, sr = librosa.load(str(mp3), sr=22050, mono=True)
    oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=512)
    _, beats = librosa.beat.beat_track(onset_envelope=oenv, sr=sr, hop_length=512, units="time", tightness=120)
    rms = librosa.feature.rms(y=y, hop_length=512)[0]
    d = {"beats": np.asarray(beats).tolist(), "rms_t": librosa.times_like(rms, sr=sr, hop_length=512)[::4].tolist(),
         "rms": rms[::4].tolist(), "duration": len(y) / sr}
    cache.write_text(json.dumps(d))
    return d


def beat_grid(beats, win=4) -> np.ndarray:
    """Local linear fit over +-win beats: keeps tempo and phase changes, drops onset-frame jitter."""
    b = np.asarray(beats)
    k = np.arange(len(b))
    return np.array([np.polyval(np.polyfit(k[max(0, i - win):i + win + 1], b[max(0, i - win):i + win + 1], 1), i)
                     for i in range(len(b))])


def nod_sizes(grid, rms_t, rms) -> np.ndarray:
    """Per-beat nod size from loudness, eased over a few beats; 0 in near-silence."""
    db = 20 * np.log10(np.maximum(np.asarray(rms), 1e-5))
    rt = np.asarray(rms_t)
    per = np.array([db[(rt >= a) & (rt < a + 0.6)].mean() if ((rt >= a) & (rt < a + 0.6)).any() else -100.0
                    for a in grid])
    lo, hi = np.percentile(per, 15), np.percentile(per, 90)
    s = np.clip(0.55 + 0.55 * (per - lo) / max(hi - lo, 1e-6), 0.45, 1.1)
    s[per < hi - 30] = 0
    out = s.copy()
    for i in range(1, len(s)):
        out[i] = 0.6 * out[i - 1] + 0.4 * s[i]
    out[s == 0] = 0
    return out


class Motion:
    """Nod (0 top .. 1 bottom, bottom on the beat), torso and sway for any time, from a beat list."""

    def __init__(self, grid, sizes, end: float):
        p0, p1 = grid[1] - grid[0], grid[-1] - grid[-2]
        n_pre = int(np.ceil(max(grid[0], 0) / p0)) + 2
        n_post = int(np.ceil(max(end - grid[-1], 0) / p1)) + 2
        self.t = np.concatenate([grid[0] - p0 * np.arange(n_pre, 0, -1), grid, grid[-1] + p1 * np.arange(1, n_post + 1)])
        self.s = np.concatenate([np.full(n_pre, sizes[0]), sizes, np.zeros(n_post)])

    def _at(self, t):
        k = int(np.searchsorted(self.t, t, side="right") - 1)
        return k, (t - self.t[k]) / (self.t[k + 1] - self.t[k])

    def nod(self, t):
        k, ph = self._at(t)
        near = k if ph < 0.5 else k + 1               # size changes at the top of the nod, where it is 0
        return ACCENT[near % 4] * self.s[near] * ((1 + np.cos(2 * np.pi * ph)) / 2) ** GAMMA

    def frame(self, t):
        k, ph = self._at(t)
        return self.nod(t), self.nod(t - 2 / FPS), np.sin(np.pi * (k + ph))


# ---------------------------------------------------------------- tracklist


def tracklist(mp3: Path) -> tuple[str, str, list[tuple[int, str]]]:
    """Panel header, subheader and entries from the mp3's tags; consecutive entries of one song merged."""
    mm = load("mixtags")
    tags = mm.tags_of(mp3)
    title = str(tags["TIT2"].text[0]) if "TIT2" in tags else mp3.stem
    date = str(tags["TDRC"].text[0]) if "TDRC" in tags else ""
    rows = []
    for ln in mm.bullets(mm.lyrics_of(tags)).splitlines():
        m = mm.TRACK_LINE.match(ln)
        if not m:
            continue
        name = re.split(r"\s+\((?=[a-z\"'“‘])", m.group(4).split("  (")[0], maxsplit=1)[0]  # drop "(the chorus) over X"
        name = re.sub(r"\s+over\s+.*$", "", name).strip()
        t = int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
        if not rows or rows[-1][1] != name:
            rows.append((t, name))
    if not rows:
        rows = [(0, f"{tags['TPE1'].text[0] if 'TPE1' in tags else ARTIST} - {title}")]
    head = re.sub(r"[ _]+(\d{4}-\d{2}-\d{2}|[A-Z][a-z]{2}-\d{1,2}-\d{4})(\s+v\d+)?$", "", title).replace("_", " ")
    return head, f"{ARTIST.upper()}  ·  {date}" if date else ARTIST.upper(), rows


def stamp(secs: int, youtube: bool = False) -> str:
    h, rem = divmod(int(secs), 3600)
    if h:
        return f"{h}:{rem // 60:02d}:{rem % 60:02d}"
    return f"{rem // 60}:{rem % 60:02d}" if youtube else f"{rem // 60:02d}:{rem % 60:02d}"


def panel_states(head: str, sub: str, rows, work: Path, end: float,
                 hide_upcoming: bool = False) -> tuple[list[Path], list[float], list[float]]:
    """mix_video.py's overlay PNGs, and for each one when it starts showing (its dissolve steps included).
    ``hide_upcoming`` lists only the playing entry and the ones before it."""
    mv = load("mix_video")
    tl = work / "tracklist.txt"
    tl.write_text(head + "\n" + "".join(f"{stamp(t)}  {n}\n" for t, n in rows))
    _, tracks = mv.parse_tracklist(tl)
    ovdir = work / "ov"
    mv.render_overlays(mv.Overlay(tracks, head, sub, hide_upcoming), ovdir)
    files, starts = [ovdir / "ov_00.png"], [0.0]
    for i, tr in enumerate(tracks[1:], 1):
        for k in range(1, mv.STEPS + 1):
            files.append(ovdir / f"ovx_{i:02d}_{k}.png")
            starts.append(tr["t"] + (k - 1) * mv.STEP_DUR)
        files.append(ovdir / f"ov_{i:02d}.png")
        starts.append(tr["t"] + mv.STEPS * mv.STEP_DUR)
    return files, starts, [t["t"] for t in tracks]


# ---------------------------------------------------------------- frames

G: dict = {}


def init(cfg: dict) -> None:
    base = np.asarray(ImageOps.fit(Image.open(cfg["base"]).convert("RGB"), (W, H)), dtype=np.float32)
    head, body, box = weights()
    G.update(cfg, base=base, head=head, body=body, box=box)
    if cfg["panel"]:
        G["fill"] = np.asarray(ImageOps.fit(Image.open(cfg["base"]).convert("RGB"), (W, H)).filter(ImageFilter.GaussianBlur(28)),
                               dtype=np.float32) * 0.94
        ramp = np.clip(np.arange(W - SHIFT) / FEATHER, 0, 1) ** 1.5
        G["feather"] = ramp[None, :, None].astype(np.float32)


@lru_cache(maxsize=4)
def overlay(path: str) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(Image.open(path).convert("RGBA"), dtype=np.float32)[:, :PANEL_X]
    return a[..., :3], a[..., 3:4] / 255


def render(job) -> bytes:
    b, bb, sw, ov = job
    y0, y1, x0, x1 = G["box"]
    Y, X = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dy = AMP * b * G["head"] + BODY * bb * G["body"]
    dx = SWAY * sw * G["head"]
    img = G["base"]
    pic = img.copy()
    for c in range(3):
        pic[y0:y1, x0:x1, c] = map_coordinates(img[:, :, c], [Y - dy, X - dx], order=3, mode="nearest")
    if G["panel"]:
        out = G["fill"].copy()
        out[:, SHIFT:] += (pic[:, :W - SHIFT] - out[:, SHIFT:]) * G["feather"]
        rgb, a = overlay(ov)
        out[:, :PANEL_X] = out[:, :PANEL_X] * (1 - a) + rgb * a
        pic = out
    return np.clip(pic + 0.5, 0, 255).astype(np.uint8).tobytes()


def encode(out: Path, audio: list[str], title: str | None, loop: bool = False) -> subprocess.Popen:
    meta = ["-metadata", f"title={title}", "-metadata", f"artist={ARTIST}"] if title else []
    # videotoolbox warms up over its first frames, which pops at a loop's wrap; a loop is short enough for libx264
    vcodec = (["-c:v", "libx264", "-preset", "slow", "-crf", "16", "-tune", "film"] if loop else
              ["-c:v", "h264_videotoolbox", "-b:v", "4M", "-maxrate", "6M", "-bufsize", "8M", "-profile:v", "high"])
    return subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         *audio, "-map", "0:v", *(["-map", "1:a", "-c:a", "aac", "-b:a", "320k"] if audio else ["-an"]),
         "-map_chapters", "-1",   # ffmpeg 9 writes mp4 chapter times wrong past ~1:46; YouTube reads the description
         *meta,
         "-vf", "scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=pc:out_range=tv,format=yuv420p,"
                "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv",
         *vcodec, "-g", str(2 * FPS), "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE)


def run(jobs: list, cfg: dict, enc: subprocess.Popen, workers: int) -> None:
    with Pool(workers, initializer=init, initargs=(cfg,)) as pool:
        for i, fr in enumerate(pool.imap(render, jobs, chunksize=8)):
            enc.stdin.write(fr)
            if i % 1440 == 0:
                print(f"  frame {i}/{len(jobs)}", flush=True)
    enc.stdin.close()
    if enc.wait():
        sys.exit("ffmpeg failed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mp3", nargs="?", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--no-panel", action="store_true", help="full-frame picture, no tracklist")
    ap.add_argument("--test", type=float, nargs=2, metavar=("START", "DUR"), help="render a slice into the build folder")
    ap.add_argument("--phase", type=float, default=0.0, help="move nods by this fraction of a beat (0.5 = off-beat)")
    ap.add_argument("--loop", type=float, metavar="BPM", help="no mix: a silent seamless loop at this tempo")
    ap.add_argument("--beats", type=int, default=16, help="loop length in beats (multiple of 4)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--image", type=Path, help="the still to animate (cropped to 1280x720); default $HEADBOB_IMAGE")
    ap.add_argument("--head", help="cx,cy,rx,ry of the head ellipse in the 1280x720 frame; default $HEADBOB_HEAD")
    a = ap.parse_args()
    if a.image:
        os.environ["HEADBOB_IMAGE"] = str(a.image.expanduser().resolve())
    if a.head:
        os.environ["HEADBOB_HEAD"] = a.head
    want_head = tuple(int(v) for v in a.head.split(",")) if a.head else HEAD
    if (a.image and a.image.expanduser().resolve() != BASE.resolve()) or want_head != HEAD:
        # BASE and HEAD are read at import, in this process and in every worker: start again with the new values
        os.execv(sys.executable, [sys.executable, __file__, *sys.argv[1:]])
    if not BASE.exists():
        ap.error(f"no still at {BASE}: pass --image (and --head) or set HEADBOB_IMAGE")
    sys.stdout.reconfigure(line_buffering=True)
    cfg = {"base": str(BASE), "panel": False}

    if a.loop:
        if a.beats % 4:
            ap.error("--beats must be a multiple of 4 (the nod accents repeat every bar)")
        n = int(round(a.beats * FPS * 60 / a.loop))
        bpm = a.beats * FPS * 60 / n                      # whole frames per loop; tempo moves a hair if it must
        grid = np.arange(-4, a.beats + 5) * (n / a.beats) / FPS
        mo = Motion(grid, np.ones(len(grid)), n / FPS)
        out = (a.out or MOVIES / f"head bob loop {bpm:.1f} BPM.mp4").expanduser()
        jobs = [(*mo.frame(i / FPS), None) for i in range(n)]
        run(jobs, cfg, encode(out, [], None, loop=True), a.workers)
        print(f"done: {out} ({n} frames, {a.beats} beats at {bpm:.2f} BPM, loops seamlessly)")
        return

    if not a.mp3:
        ap.error("give a mix mp3, or --loop BPM")
    mp3 = a.mp3.expanduser().resolve()
    work = WORK / load("mixtags").slug(mp3.stem)
    work.mkdir(parents=True, exist_ok=True)
    out = (a.out or MOVIES / f"{mp3.stem} (head bob).mp4").expanduser()
    if a.test:
        out = work / f"test-{a.test[0]:g}-{a.test[1]:g}.mp4"
    elif out.exists() and not a.force:
        sys.exit(f"{out} exists; pass --force to overwrite it")

    d = analyse(mp3, work / "beats.json")
    grid = beat_grid(d["beats"])
    if a.phase:
        grid = grid + a.phase * np.median(np.diff(grid))
    mo = Motion(grid, nod_sizes(grid, d["rms_t"], d["rms"]), d["duration"])
    head, sub, rows = tracklist(mp3)
    yt = "".join(f"{stamp(t, youtube=True)} {n}\n" for t, n in rows)
    (work / "timestamps.txt").write_text(yt)

    t0, dur = a.test if a.test else (0.0, d["duration"])
    times = t0 + np.arange(int(np.ceil(dur * FPS))) / FPS
    ovs = [None] * len(times)
    if not a.no_panel:
        cfg["panel"] = True
        files, starts, _ = panel_states(head, sub, rows, work, d["duration"])
        idx = np.searchsorted(np.asarray(starts), times, side="right") - 1
        ovs = [str(files[i]) for i in idx]
    jobs = [(*mo.frame(t), ov) for t, ov in zip(times, ovs)]
    tempo = 60 / np.median(np.diff(grid))
    print(f"{mp3.name}: {d['duration'] / 60:.1f} min, {len(grid)} beats (~{tempo:.1f} BPM), {len(rows)} entries"
          f"{'' if a.no_panel else ', with panel'} -> {out}", flush=True)
    audio = ["-ss", f"{t0:.3f}", "-t", f"{len(times) / FPS:.3f}", "-i", str(mp3)]
    run(jobs, cfg, encode(out, audio, head if not a.test else None), a.workers)
    print(f"done: {out}\nYouTube timestamps ({work / 'timestamps.txt'}):\n{yt}", end="")


if __name__ == "__main__":
    main()
