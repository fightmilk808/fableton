"""Layered video for a mix: a multicam base, a texture clip blended in by loudness, a cut-out double exposure on the
drops, a punch-in on every beat, a flash on every track change, RGB split on the loudest bars, then the tracklist panel.

The base is a multicam render (for example AI-generated shots of a DJ); the cut-out is any transparent PNG. Everything is timed from the mix itself:
beats and loudness from mix_video_headbob.analyse, section starts from the synced-lyrics tracklist.

usage: python mix_video_layered.py MIX.mp3 --base MULTICAM.mp4 [--texture smoke.mp4]
           [--cutout person.png] [--stamp logo.png] [--out MP4] [--test START DUR] [--workers 4] [--no-panel] [--force]
  --base is a no-panel render from mix_video_multicam.py (any 1280x720 24 fps video works).
  writes $FABLETON_MOVIES/<mp3 name> (layered).mp4; build in $FABLETON_WORK/layered/<slug>/.
"""
from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from fabpaths import ARTIST, MOVIES, WORK as _WORK  # noqa: E402

HERE = Path(__file__).resolve().parent
WORK = _WORK / "layered"
W, H, FPS = 1280, 720, 24
SHIFT, FEATHER, PANEL_X = 140, 90, 620
SEG_ENC = ["-c:v", "h264_videotoolbox", "-b:v", "12M", "-maxrate", "16M", "-bufsize", "20M", "-g", "24", "-pix_fmt", "yuv420p"]


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def duration(p: Path) -> float:
    return float(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "format=duration",
                                 "-of", "csv=p=0", str(p)], capture_output=True, text=True, check=True).stdout)


def smooth(x: np.ndarray, attack: int, release: int) -> np.ndarray:
    """Envelope follower on a per-frame signal: quick up, slow down."""
    y = np.empty_like(x)
    v = x[0]
    for i, s in enumerate(x):
        k = 1 / attack if s > v else 1 / release
        v += (s - v) * k
        y[i] = v
    return y


# ---------------------------------------------------------------- per-frame control signals


def controls(d: dict, rows: list, n: int) -> dict:
    """Arrays of length n (one per output frame): nod, loud, drop, flash, section index."""
    hb = load("mix_video_headbob")
    grid = hb.beat_grid(d["beats"])
    mo = hb.Motion(grid, np.ones(len(grid)), d["duration"])
    t = np.arange(n) / FPS
    nod = np.array([mo.nod(x) for x in t])
    db = 20 * np.log10(np.maximum(np.asarray(d["rms"]), 1e-5))
    lo, hi = np.percentile(db, 10), np.percentile(db, 96)
    loud_raw = np.clip((np.interp(t, d["rms_t"], db) - lo) / max(hi - lo, 1e-6), 0, 1)
    loud = smooth(loud_raw, 3, 18)
    bar = 4 * np.median(np.diff(grid))
    drop = smooth((loud > 0.72).astype(np.float32), int(FPS * 0.3), int(FPS * bar))   # eases in over a bar
    flash = np.zeros(n, np.float32)
    starts = [float(s) for s, _ in rows[1:]]
    for s in starts:
        i0 = int(round(s * FPS))
        k = np.arange(i0, min(n, i0 + int(FPS * 0.5)))
        flash[k] = np.maximum(flash[k], np.exp(-(k - i0) / (FPS * 0.12)))
    section = np.searchsorted(np.array([0.0] + starts), t, side="right") - 1
    return {"nod": nod, "loud": loud, "drop": drop, "flash": flash, "section": section}


# ---------------------------------------------------------------- compositing

G: dict = {}


def reader(path: Path, t0: float, frames: int, loop: bool) -> subprocess.Popen:
    pre = ["-stream_loop", "-1"] if loop else []
    return subprocess.Popen(["ffmpeg", "-v", "error", *pre, "-ss", f"{t0:.3f}", "-i", str(path), "-an",
                             "-vf", f"fps={FPS},scale={W}:{H}", "-frames:v", str(frames),
                             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, bufsize=10 ** 8)


def read_frame(p: subprocess.Popen) -> np.ndarray | None:
    buf = p.stdout.read(W * H * 3)
    if len(buf) < W * H * 3:
        return None
    return np.frombuffer(buf, np.uint8).reshape(H, W, 3).astype(np.float32)


def zoom(img: np.ndarray, z: float) -> np.ndarray:
    if z <= 1.0005:
        return img
    cw, ch = int(W / z), int(H / z)
    x0, y0 = (W - cw) // 2, (H - ch) // 2
    crop = Image.fromarray(np.clip(img[y0:y0 + ch, x0:x0 + cw], 0, 255).astype(np.uint8))
    return np.asarray(crop.resize((W, H), Image.BILINEAR), dtype=np.float32)


def screen(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    return a + k * (255 - a) * b / 255


def render_range(job: tuple) -> Path:
    """One worker: frames [f0, f1) of the final picture, written as a silent segment."""
    f0, f1, idx, cfg = job
    n = f1 - f0
    base = reader(cfg["base"], f0 / FPS, n, False)
    tex = reader(cfg["texture"], (f0 / FPS) % cfg["tex_len"], n, True) if cfg["texture"] else None
    c = cfg["ctl"]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    vig = 1 - 0.35 * np.clip(np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) - 0.55, 0, 1) ** 1.5
    vig = vig[..., None]
    cut = cfg["cutout"]
    if cut is not None:
        cut_rgb, cut_a = cut
    stamp = cfg["stamp"]
    feather = (np.clip(np.arange(W - SHIFT) / FEATHER, 0, 1) ** 1.5)[None, :, None].astype(np.float32)
    ov_files, ov_starts = cfg["panel"] if cfg["panel"] else ([], [])
    ov_cache: dict = {}

    def overlay(i):
        k = int(np.searchsorted(np.asarray(ov_starts), i / FPS, side="right") - 1)
        f = ov_files[k]
        if f not in ov_cache:
            a = np.asarray(Image.open(f).convert("RGBA"), dtype=np.float32)[:, :PANEL_X]
            ov_cache[f] = (a[..., :3], a[..., 3:4] / 255)
        return ov_cache[f]

    dest = cfg["work"] / "seg" / f"{idx:03d}.mp4"
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", *SEG_ENC, str(dest)], stdin=subprocess.PIPE)
    for i in range(f0, f1):
        img = read_frame(base)
        if img is None:
            img = np.zeros((H, W, 3), np.float32)
        nod, loud, drop, flash, sec = c["nod"][i], c["loud"][i], c["drop"][i], c["flash"][i], int(c["section"][i])
        # beat punch: a 3.5 % push on the hit, deeper in the drops
        img = zoom(img, 1 + (0.02 + 0.03 * drop) * nod)
        # texture: smoke and lights screened in, almost gone in quiet passages
        if tex is not None:
            tx = read_frame(tex)
            if tx is not None:
                hue_shift = (sec * 37) % 3                     # each section leans on a different channel
                tx = np.roll(tx, hue_shift, axis=2)
                img = screen(img, tx, 0.10 + 0.55 * loud ** 2)
        # Cut-out double exposure on the drops: big, bobbing, flipped every other section
        if cut is not None and drop > 0.4:
            a = cut_a * (0.16 * (drop - 0.4) / 0.6 * (0.75 + 0.25 * loud))
            rgb = cut_rgb
            if sec % 2:
                a, rgb = a[:, ::-1], rgb[:, ::-1]
            dy = int(14 * nod)
            sl = (slice(dy, H), slice(0, W)); sr = (slice(0, H - dy), slice(0, W))
            img[sl] = img[sl] * (1 - a[sr]) + screen(img[sl], rgb[sr], 1.0) * a[sr]
        # RGB split on the loudest bars
        if loud > 0.82:
            s = int(2 + 8 * nod)
            img[:, :, 0] = np.roll(img[:, :, 0], -s, axis=1)
            img[:, :, 2] = np.roll(img[:, :, 2], s, axis=1)
        img = img * vig
        if flash > 0.01:
            img = img + (255 - img) * (0.6 * flash)
            if stamp is not None and flash > 0.25:
                srgb, sa = stamp
                sa2 = sa * min(1.0, (flash - 0.25) * 1.6)
                img = img * (1 - sa2) + srgb * sa2
        if cfg["panel"]:
            small = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).resize((160, 90), Image.BILINEAR)
            fill = np.asarray(small.filter(ImageFilter.GaussianBlur(4)).resize((W, H), Image.BILINEAR), dtype=np.float32) * 0.8
            out = fill
            out[:, SHIFT:] += (img[:, :W - SHIFT] - out[:, SHIFT:]) * feather
            rgb, a = overlay(i)
            out[:, :PANEL_X] = out[:, :PANEL_X] * (1 - a) + rgb * a
            img = out
        enc.stdin.write(np.clip(img + 0.5, 0, 255).astype(np.uint8).tobytes())
    enc.stdin.close()
    enc.wait()
    base.wait()
    if tex is not None:
        tex.kill()
    return dest


def prep_layer(path: Path | None, width: int | None, bottom: bool) -> tuple[np.ndarray, np.ndarray] | None:
    """An RGBA PNG as full-frame (rgb, alpha) arrays, scaled to ``width`` and bottom-centred or centred."""
    if not path:
        return None
    im = Image.open(path).convert("RGBA")
    if width:
        im = im.resize((width, int(im.height * width / im.width)), Image.LANCZOS)
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    x = (W - im.width) // 2
    y = H - im.height if bottom else (H - im.height) // 2
    canvas.alpha_composite(im, (max(x, 0), max(y, 0)), (max(-x, 0), max(-y, 0)))
    a = np.asarray(canvas, dtype=np.float32)
    return a[..., :3], a[..., 3:4] / 255


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mp3", type=Path)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--texture", type=Path)
    ap.add_argument("--cutout", type=Path)
    ap.add_argument("--stamp", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--test", type=float, nargs=2, metavar=("START", "DUR"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-panel", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    hb, mv, mm = load("mix_video_headbob"), load("mix_video"), load("mixtags")

    mp3 = a.mp3.expanduser().resolve()
    work = WORK / mm.slug(mp3.stem)
    (work / "seg").mkdir(parents=True, exist_ok=True)
    out = (a.out or MOVIES / f"{mp3.stem} (layered).mp4").expanduser()
    if a.test:
        out = work / f"test-{a.test[0]:g}-{a.test[1]:g}.mp4"
    elif out.exists() and not a.force:
        sys.exit(f"{out} exists; pass --force to overwrite it")

    d = hb.analyse(mp3, work / "beats.json")
    head, sub, rows = hb.tracklist(mp3)
    end = min(d["duration"], duration(a.base))
    n_all = int(round(end * FPS))
    ctl = controls(d, rows, n_all)

    texture = None
    if a.texture:
        texture = work / f"tex-{a.texture.stem}.mp4"           # forward-then-reverse loop, so the smoke never jumps
        if not texture.exists():
            mv.build_unit(a.texture.expanduser().resolve(), texture)
    panel = None
    if not a.no_panel:
        files, starts, _ = hb.panel_states(head, sub, rows, work, end)
        panel = ([str(f) for f in files], starts)
    cfg = {"base": a.base.expanduser().resolve(), "texture": texture, "tex_len": duration(texture) if texture else 0,
           "cutout": prep_layer(a.cutout, 980, True), "stamp": prep_layer(a.stamp, 260, False),
           "ctl": ctl, "panel": panel, "work": work}

    f0 = int(round(a.test[0] * FPS)) if a.test else 0
    f1 = min(n_all, f0 + int(round(a.test[1] * FPS))) if a.test else n_all
    for old in (work / "seg").glob("*.mp4"):
        old.unlink()
    edges = np.linspace(f0, f1, a.workers + 1).astype(int)
    jobs = [(int(edges[k]), int(edges[k + 1]), k, cfg) for k in range(a.workers) if edges[k + 1] > edges[k]]
    print(f"{mp3.name}: {end / 60:.1f} min, {len(rows)} entries, frames {f0}-{f1} in {len(jobs)} workers -> {out}", flush=True)
    with Pool(len(jobs)) as pool:
        segs = pool.map(render_range, jobs)
    (work / "segs.txt").write_text("".join(f"file {mv.concat_quote(s)}\n" for s in segs))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(work / "segs.txt"),
                    "-ss", f"{f0 / FPS:.3f}", "-t", f"{(f1 - f0) / FPS:.3f}", "-i", str(mp3),
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", "-map_chapters", "-1",
                    "-movflags", "+faststart", "-metadata", f"title={head}", "-metadata", f"artist={ARTIST}", str(out)],
                   check=True)
    yt = "".join(f"{hb.stamp(t, youtube=True)} {n}\n" for t, n in rows)
    (work / "timestamps.txt").write_text(yt)
    print(f"done: {out}")


if __name__ == "__main__":
    main()
