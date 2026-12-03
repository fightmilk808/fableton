#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["pillow>=10", "numpy>=1.26"]
# ///
"""Make the video for a mix: one looping clip per track, 1 s crossfades, a tracklist overlay, the mix audio.

Every track gets one scene: a ping-pong loop of one clip (forward then reverse, 24 fps, 1280x720)
that starts at the track's listed time and cross-fades from the last scene over 1 s. A panel on the
left lists every track small and the playing one big and bold, and dissolves to the next state over
0.5 s when a track starts.

    uv run mix_video.py --audio MIX.mp3 --tracklist tracklist.txt --clips CLIPS/ --map clips.json \\
        --out "Mix.mp4"
    uv run mix_video.py ... --dry-run   # plan, filter graph and ffmpeg command only; nothing rendered
    uv run mix_video.py ... --test 3    # 3 s per track, written to WORK/test-3s.mp4

The map (JSON) gives every track a clip, keyed by track number (1 = first line of the tracklist):

    {"tracks": {"1": {"clip": "disco.mp4"},
                "2": {"clip": "marquee.mp4", "fit": "boxed", "crop": "960:720:164:0"},
                "4": {"clip": "pump-title.mp4", "title_card": true},
                "9": {"clip": "disco.mp4", "hflip": true, "hue": 170, "sat": 1.15, "zoom": 1.3}}}

Per-track keys:
    clip        file in --clips (or an absolute path)
    title_card  true when the clip shows this track's name. It is drawn as an inset clear of the
                panel, and it may not play under any other track.
    fit         "auto" (default: boxed when the clip has black bars), "full" or "boxed". A boxed
                clip sits right-aligned over a blurred, darkened fill of itself.
    crop        "w:h:x:y" content box of a boxed clip (default: cropdetect)
    hflip, vflip, hue (degrees), sat, zoom (>= 1, centre crop)
                the look. A clip used again gets a different look; without one, a preset is picked.
    note        free text, ignored
Top-level "title" and "subtitle" override the panel header (default: from the tracklist's first line).

Encodes with h264_videotoolbox (libx264 runs below realtime in Claude's shell). Text is drawn with
Pillow, because this ffmpeg has no drawtext.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from fabpaths import ARTIST  # noqa: E402

try:
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter, ImageFont
except ImportError:
    sys.exit("mix_video.py needs Pillow and numpy: run it with `uv run`, or from a venv that has both.")

W, H, FPS = 1280, 720, 24
XF = 1.0  # scene crossfade, seconds
STEPS, STEP_DUR = 5, 0.1  # overlay dissolve: 5 blended states over 0.5 s
MIN_SCENE = 1.5  # shortest track the timeline can hold, seconds
PANEL_W, X0, ROWS_TOP = 620, 40, 112
INSET = (380, 112, 880, 496)  # x, y, w, h of a title-card clip, clear of the panel
GOLD = (255, 210, 63)
WHITE = (255, 255, 255)
IMPACT = "/System/Library/Fonts/Supplemental/Impact.ttf"
NARROW = "/System/Library/Fonts/Supplemental/Arial Narrow Bold.ttf"

NORMALIZE = (
    f"fps={FPS},scale={W}:{H}:force_original_aspect_ratio=decrease,"
    f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1"
)
UNIT_ENC = ["-c:v", "h264_videotoolbox", "-b:v", "16M", "-maxrate", "24M", "-bufsize", "32M", "-g", "24"]
OUT_ENC = [
    "-c:v", "h264_videotoolbox", "-b:v", "5M", "-maxrate", "8M", "-bufsize", "10M", "-profile:v", "high",
    "-pix_fmt", "yuv420p", "-r", str(FPS), "-g", str(2 * FPS),
    "-c:a", "aac", "-b:a", "256k",
]  # fmt: skip
# Looks for a clip that comes back without one. Never vflip: an upside-down crowd reads as a bug.
REUSE_LOOKS = [
    {"hflip": True, "hue": 170, "sat": 1.15, "zoom": 1.3},
    {"hflip": True, "hue": -110, "zoom": 1.15},
    {"hue": 110, "sat": 1.2, "zoom": 1.4},
    {"hflip": True, "hue": 60, "sat": 1.25, "zoom": 1.2},
]
LOOK_KEYS = ("hflip", "vflip", "hue", "sat", "zoom")
MAP_KEYS = {"clip", "title_card", "fit", "crop", "note", *LOOK_KEYS}
LINE = re.compile(r"^((?:\d+:)?\d{1,2}:\d{2})\s+(.+?)(?:\s+\(([\d.]+)\s*BPM[^)]*\))?$")


class MapError(Exception):
    """The tracklist, map or clips don't fit together; the message lists every problem."""


# ---------------------------------------------------------------- inputs


def parse_tracklist(path: Path) -> tuple[str, list[dict]]:
    """Read a tracklist.txt.

    Args:
        path: lines like ``03:38  Artist - Title  (109.8 BPM native, 4B)``; the BPM part is
            optional, and a first line without a time is the mix title.

    Returns:
        The mix title (text of the first line up to " (") and the tracks in order, each with
        ``n`` (1-based), ``t`` (seconds), ``stamp``, ``artist`` and ``title``.
    """
    header, tracks = "", []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        m = LINE.match(line)
        if not m:
            if not header and not tracks:
                header = re.split(r"\s+\(|\s+[—–]\s+", line, maxsplit=1)[0].strip()
            continue
        stamp, name = m[1], m[2].strip()
        artist, title = name.split(" - ", 1) if " - " in name else ("", name)
        secs = 0
        for part in stamp.split(":"):
            secs = secs * 60 + int(part)
        tracks.append(
            {"n": len(tracks) + 1, "t": float(secs), "stamp": stamp, "artist": artist.strip(),
             "title": title.strip()}
        )  # fmt: skip
    return header, tracks


def probe_duration(path: Path) -> float:
    """Return a media file's duration in seconds (ffprobe)."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    return float(out.strip())


def load_map(map_path: Path, tracks: list[dict], clips_dir: Path) -> tuple[dict, list[dict]]:
    """Read the track->clip map and check it against the tracklist.

    Enforces the two rules: a title-card clip plays only under the track it names, and a clip that
    comes back gets a look (flip, hue, zoom) unlike every earlier use of it; a reuse without a look
    gets one of ``REUSE_LOOKS``.

    Args:
        map_path: the JSON map (see the module docstring).
        tracks: from ``parse_tracklist``.
        clips_dir: where relative clip names live.

    Returns:
        The raw map and one scene dict per track, in track order.

    Raises:
        MapError: listing every problem found, not just the first.
    """
    raw = json.loads(map_path.read_text())
    entries = raw.get("tracks")
    if isinstance(entries, list):
        entries = {str(i + 1): e for i, e in enumerate(entries)}
    if not isinstance(entries, dict):
        raise MapError(f'{map_path}: needs a "tracks" object keyed by track number')
    errors = []
    known = {str(t["n"]) for t in tracks}
    extra = sorted(set(entries) - known, key=lambda k: (len(k), k))
    if extra:
        errors.append(f"map has tracks the tracklist doesn't ({len(tracks)} tracks): {', '.join(extra)}")

    scenes = []
    for tr in tracks:
        label = f"track {tr['n']} ({tr['artist']} - {tr['title']})"
        e = entries.get(str(tr["n"]))
        if e is None:
            errors.append(f"{label}: no clip in the map")
            continue
        if isinstance(e, str):
            e = {"clip": e}
        if unknown := set(e) - MAP_KEYS:
            errors.append(f"{label}: unknown keys {sorted(unknown)} (allowed: {sorted(MAP_KEYS)})")
        if "clip" not in e:
            errors.append(f"{label}: no clip")
            continue
        clip = Path(e["clip"]).expanduser()
        clip = (clip if clip.is_absolute() else clips_dir / clip).resolve()
        if not clip.is_file():
            errors.append(f"{label}: clip not found: {clip}")
        fit = e.get("fit", "auto")
        if fit not in ("auto", "full", "boxed"):
            errors.append(f'{label}: fit must be "auto", "full" or "boxed", not {fit!r}')
        crop = None
        if "crop" in e:
            try:
                crop = tuple(int(v) for v in str(e["crop"]).split(":"))
                cw, ch, cx, cy = crop
                assert cw > 0 and ch > 0 and cx >= 0 and cy >= 0 and cx + cw <= W and cy + ch <= H
            except (ValueError, AssertionError):
                errors.append(f'{label}: crop must be "w:h:x:y" inside {W}x{H}, not {e["crop"]!r}')
                crop = None
        look = {k: e[k] for k in LOOK_KEYS if k in e and e[k] not in (False, 0, None)}
        if float(look.get("zoom", 1)) < 1:
            errors.append(f"{label}: zoom must be >= 1")
        scenes.append(
            {"track": tr["n"], "label": label, "clip": clip, "title_card": bool(e.get("title_card")),
             "fit": fit, "crop": crop, "look": look, "auto_look": False, "note": e.get("note", "")}
        )  # fmt: skip

    by_clip: dict[Path, list[dict]] = {}
    for s in scenes:
        by_clip.setdefault(s["clip"], []).append(s)
    for clip, uses in by_clip.items():
        cards = [u["track"] for u in uses if u["title_card"]]
        if cards and len(uses) > 1:
            others = [u["track"] for u in uses if u["track"] != cards[0]]
            errors.append(
                f"{clip.name} names track {cards[0]} (title card), so it plays only under that track; "
                f"it is also mapped to track {', '.join(map(str, others))}"
            )

    n_auto = 0
    for clip, uses in by_clip.items():
        looks = [uses[0]["look"]]
        for s in uses[1:]:
            if not s["look"]:
                order = REUSE_LOOKS[n_auto % len(REUSE_LOOKS):] + REUSE_LOOKS[: n_auto % len(REUSE_LOOKS)]
                pick = next((dict(lk) for lk in order if lk not in looks), None)
                if pick is None:
                    errors.append(f"{s['label']}: {clip.name} is used {len(uses)} times; give each use a look")
                    continue
                s["look"], s["auto_look"] = pick, True
                n_auto += 1
            elif s["look"] in looks:
                errors.append(f"{s['label']}: reuses {clip.name} with the same look as an earlier track")
            looks.append(s["look"])
    if errors:
        raise MapError("\n".join(errors))
    return raw, scenes


def detect_box(clip: Path) -> tuple[int, int, int, int]:
    """Find a clip's picture inside its black bars, in the normalized 1280x720 frame.

    Returns:
        (w, h, x, y); the full frame when there are no bars.
    """
    err = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(clip), "-an",
         "-vf", f"{NORMALIZE},cropdetect=round=2:reset=0", "-f", "null", "-"],
        capture_output=True, text=True,
    ).stderr  # fmt: skip
    found = re.findall(r"crop=(\d+):(\d+):(\d+):(\d+)", err)
    if not found:
        return W, H, 0, 0
    w, h, x, y = map(int, found[-1])
    if w >= W - 8:
        w, x = W, 0
    if h >= H - 8:
        h, y = H, 0
    return w, h, x, y


# ---------------------------------------------------------------- loop units


def unit_path(work: Path, clip: Path) -> Path:
    """Where the cached ping-pong unit of ``clip`` lives; the name changes when the clip does."""
    st = clip.stat()
    key = hashlib.sha1(f"{clip}|{st.st_size}|{st.st_mtime_ns}|pingpong-v1".encode()).hexdigest()[:8]
    slug = re.sub(r"[^A-Za-z0-9]+", "-", clip.stem).strip("-")[:40] or "clip"
    return work / "units" / f"{slug}-{key}.mp4"


def build_unit(clip: Path, dest: Path) -> None:
    """Render a seamless forward-then-reverse loop of ``clip`` at 1280x720, 24 fps, no audio.

    The forward half drops its first frame and the reverse half drops its first frame too, so
    neither turnaround holds a frame: F1..Fn, Fn-1..F0, then F1 again.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp.mp4")
    graph = (
        f"[0:v]{NORMALIZE},format=yuv420p,split[f][r];"
        "[f]trim=start_frame=1,setpts=PTS-STARTPTS[fw];"
        "[r]reverse,trim=start_frame=1,setpts=PTS-STARTPTS[bw];"
        "[fw][bw]concat=n=2:v=1:a=0[v]"
    )
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-hwaccel", "videotoolbox", "-i", str(clip),
         "-filter_complex", graph, "-map", "[v]", "-an", *UNIT_ENC, "-r", str(FPS), str(tmp)],
        check=True,
    )  # fmt: skip
    tmp.replace(dest)


# ---------------------------------------------------------------- overlay


@lru_cache(maxsize=None)
def font(path: str, size: int) -> ImageFont.FreeTypeFont:
    """Load a TrueType font once per size."""
    return ImageFont.truetype(path, size)


def fit_size(draw: ImageDraw.ImageDraw, s: str, path: str, size: int, max_w: float, floor: int) -> int:
    """Largest size from ``size`` down to ``floor`` at which ``s`` fits in ``max_w``."""
    while size > floor and draw.textlength(s, font=font(path, size)) > max_w:
        size -= 1
    return size


def ellipsize(draw: ImageDraw.ImageDraw, s: str, f: ImageFont.FreeTypeFont, max_w: float) -> str:
    """Cut ``s`` with an ellipsis so it fits in ``max_w``."""
    if draw.textlength(s, font=f) <= max_w:
        return s
    while s and draw.textlength(s + "…", font=f) > max_w:
        s = s[:-1]
    return s.rstrip() + "…"


def wrap(draw: ImageDraw.ImageDraw, s: str, f: ImageFont.FreeTypeFont, max_w: float) -> list[str]:
    """Split into two balanced lines; a parenthetical always starts the second line."""
    if " (" in s:
        a, b = s.split(" (", 1)
        return [a, "(" + b]
    words = s.split()
    if len(words) < 2:
        return [s]
    best = min(
        range(1, len(words)),
        key=lambda i: max(draw.textlength(" ".join(words[:i]), font=f), draw.textlength(" ".join(words[i:]), font=f)),
    )
    return [" ".join(words[:best]), " ".join(words[best:])]


def title_lines(draw: ImageDraw.ImageDraw, title: str, max_w: float) -> tuple[int, list[str]]:
    """Fit the active title: one line at 58 down to 40 px, else two lines at 46 down to 28 px."""
    t = title.upper()
    for size in range(58, 39, -2):
        if draw.textlength(t, font=font(IMPACT, size)) <= max_w:
            return size, [t]
    for size in range(46, 27, -2):
        lines = wrap(draw, t, font(IMPACT, size), max_w)
        if max(draw.textlength(ln, font=font(IMPACT, size)) for ln in lines) <= max_w:
            return size, lines
    # still too wide at the floor (a long "(what plays)" note): cut each line so it never runs over the picture
    return 28, [ellipsize(draw, ln, font(IMPACT, 28), max_w) for ln in lines]


def panel_gradient() -> Image.Image:
    """Black panel fading out to the right, 80% opaque at the left edge."""
    xs = np.arange(W, dtype=np.float32)
    a = np.clip(1 - xs / PANEL_W, 0, 1) ** 1.15 * 0.80
    arr = np.zeros((H, W, 4), dtype=np.uint8)
    arr[..., 3] = np.tile((a * 255).astype(np.uint8), (H, 1))
    return Image.fromarray(arr, "RGBA")


class Overlay:
    """Draws the tracklist panel for each active track."""

    def __init__(self, tracks: list[dict], head: str, sub: str, hide_upcoming: bool = False):
        self.tracks, self.head, self.sub, self.hide_upcoming = tracks, head, sub, hide_upcoming
        d = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
        self.title_w = PANEL_W - X0 - 70
        self.titles = [title_lines(d, t["title"], self.title_w) for t in tracks]
        block_max = max(self.block_h(i) for i in range(len(tracks)))
        room = H - 18 - ROWS_TOP - block_max
        n = len(tracks)
        self.pitch = 27.0 if n == 1 else min(27.0, room / (n - 1))
        self.window = None  # number of non-active rows shown when they don't all fit
        if hide_upcoming:
            # only played rows are listed, so the pitch stays full size and the oldest rows scroll off the top
            self.pitch, self.window = 27.0, int(room // 27)
        elif self.pitch < 20:
            self.pitch, self.window = 20.0, int(room // 20)
        self.row_size = 18 if self.pitch >= 24 else max(13, int(self.pitch * 0.72))

    def block_h(self, i: int) -> int:
        """Height of the active track's block (artist line plus one or two title lines)."""
        size, lines = self.titles[i]
        return 14 + 26 + len(lines) * (size + 6) + 10

    def render(self, active: int) -> Image.Image:
        """The full-frame RGBA overlay while track ``active`` (0-based) plays."""
        img = panel_gradient()
        shadow, glow, text = (Image.new("RGBA", (W, H), (0, 0, 0, 0)) for _ in range(3))
        ds, dg, dt = ImageDraw.Draw(shadow), ImageDraw.Draw(glow), ImageDraw.Draw(text)

        def put(xy, s, f, fill, lit=False):
            x, y = xy
            ds.text((x + 2, y + 3), s, font=f, fill=(0, 0, 0, 230))
            if lit:
                dg.text((x, y), s, font=f, fill=GOLD + (255,))
            dt.text((x, y), s, font=f, fill=fill if len(fill) == 4 else fill + (255,))

        head = self.head.upper()
        put((X0, 26), head, font(IMPACT, fit_size(dt, head, IMPACT, 38, PANEL_W - X0 - 40, 24)), WHITE)
        put((X0 + 2, 70), self.sub, font(NARROW, fit_size(dt, self.sub, NARROW, 17, PANEL_W - X0 - 40, 12)), GOLD)

        n = len(self.tracks)
        shown = range(n)
        if self.hide_upcoming:
            shown = range(max(0, active - self.window), active + 1)
        elif self.window is not None:
            lo = max(0, min(active - self.window // 3, n - 1 - self.window))
            shown = range(lo, lo + self.window + 1)
        f_row = font(NARROW, self.row_size)
        row_w = PANEL_W - X0 - 56 - 10
        y = float(ROWS_TOP)
        for i in shown:
            tr = self.tracks[i]
            if i == active:
                bh = self.block_h(i)
                dt.rounded_rectangle((X0 - 14, y + 4, X0 - 8, y + bh - 4), 3, fill=GOLD + (255,))
                who = f"{tr['stamp']}   {tr['artist'].upper()}".rstrip()
                put((X0, y + 10), who, font(NARROW, fit_size(dt, who, NARROW, 22, self.title_w + 40, 14)), GOLD)
                size, lines = self.titles[i]
                ty = y + 14 + 26
                for ln in lines:
                    put((X0, ty), ln, font(IMPACT, size), WHITE, lit=True)
                    ty += size + 6
                y += bh
            else:
                a = 110 if i < active else 190
                row = f"{tr['artist']} – {tr['title']}" if tr["artist"] else tr["title"]
                put((X0, y), tr["stamp"], f_row, (255, 255, 255, a))
                put((X0 + 56, y), ellipsize(dt, row, f_row, row_w), f_row, (255, 255, 255, a))
                y += self.pitch
        img.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(3)))
        img.alpha_composite(glow.filter(ImageFilter.GaussianBlur(9)))
        img.alpha_composite(text)
        return img


def blend(a: Image.Image, b: Image.Image, k: float) -> Image.Image:
    """Premultiplied-alpha lerp between two RGBA images (no dark fringe mid-dissolve)."""
    fa = np.asarray(a, dtype=np.float32) / 255
    fb = np.asarray(b, dtype=np.float32) / 255
    pa, pb = fa.copy(), fb.copy()
    pa[..., :3] *= fa[..., 3:4]
    pb[..., :3] *= fb[..., 3:4]
    p = pa * (1 - k) + pb * k
    out = p.copy()
    out[..., :3] = np.clip(p[..., :3] / np.clip(p[..., 3:4], 1e-6, 1), 0, 1)
    return Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGBA")


def render_overlays(ov: Overlay, ovdir: Path) -> None:
    """Write ov_NN.png per track and ovx_NN_k.png dissolve states into ``ovdir``."""
    ovdir.mkdir(parents=True, exist_ok=True)
    prev = None
    for i in range(len(ov.tracks)):
        im = ov.render(i)
        im.save(ovdir / f"ov_{i:02d}.png")
        if prev is not None:
            for k in range(1, STEPS + 1):
                blend(prev, im, k / (STEPS + 1)).save(ovdir / f"ovx_{i:02d}_{k}.png")
        prev = im


def concat_quote(p: Path) -> str:
    """Quote a path for an ffmpeg concat list."""
    return "'" + str(p).replace("'", "'\\''") + "'"


def overlay_list(starts: list[float], durs: list[float], ovdir: Path) -> str:
    """ffmpeg concat list that holds each overlay for its track and dissolves at each start."""
    lines = []
    for i, d in enumerate(durs):
        if i > 0:
            for k in range(1, STEPS + 1):
                lines += [f"file {concat_quote(ovdir / f'ovx_{i:02d}_{k}.png')}", f"duration {STEP_DUR}"]
            d -= STEPS * STEP_DUR
        lines += [f"file {concat_quote(ovdir / f'ov_{i:02d}.png')}", f"duration {d:.6f}"]
    lines.append(f"file {concat_quote(ovdir / f'ov_{len(durs) - 1:02d}.png')}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- graph


def look_filters(look: dict, w: int, h: int) -> list[str]:
    """Flip, hue and zoom filters for a scene whose picture is ``w`` x ``h``."""
    f = []
    if look.get("hflip"):
        f.append("hflip")
    if look.get("vflip"):
        f.append("vflip")
    if look.get("hue") or look.get("sat"):
        f.append(f"hue=h={float(look.get('hue', 0)):g}:s={float(look.get('sat', 1)):g}")
    z = float(look.get("zoom", 1))
    if z > 1:
        f.append(f"crop=trunc(iw/{z:g}/2)*2:trunc(ih/{z:g}/2)*2,scale={w}:{h}")
    return f


def scene_chain(i: int, sc: dict) -> str:
    """The filter chain that turns input ``i`` (a unit) into scene stream ``[s{i}]``."""
    cw, ch, cx, cy = sc["box"]
    f = ["setpts=PTS-STARTPTS"]
    if (cw, ch) != (W, H):
        f.append(f"crop={cw}:{ch}:{cx}:{cy}")
    f += look_filters(sc["look"], cw, ch)
    chain = f"[{i}:v]" + ",".join(f)
    cover = f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},boxblur=24:2"
    if sc["layout"] == "inset":
        x0, y0, bw, bh = INSET
        s = min(bw / cw, bh / ch)
        iw, ih = int(cw * s) // 2 * 2, int(ch * s) // 2 * 2
        x, y = x0 + (bw - iw) // 2, y0 + (bh - ih) // 2
        chain += (
            f",split[a{i}][b{i}];[b{i}]{cover},eq=brightness=-0.12[bg{i}];"
            f"[a{i}]scale={iw}:{ih}[fg{i}];[bg{i}][fg{i}]overlay={x}:{y}"
        )
    elif sc["layout"] == "boxed":
        chain += (
            f",split[a{i}][b{i}];[b{i}]{cover},eq=brightness=-0.15[bg{i}];"
            f"[bg{i}][a{i}]overlay={W - cw}:{(H - ch) // 2}"
        )
    return chain + f",fps={FPS},format=yuv420p,setsar=1,settb=1/{FPS}[s{i}]"


def build_graph(scenes: list[dict], starts: list[float]) -> str:
    """Scenes, their xfade chain, and the overlay on top; output label ``[v]``."""
    n = len(scenes)
    fc = [scene_chain(i, sc) for i, sc in enumerate(scenes)]
    prev = "s0"
    for i in range(1, n):
        fc.append(f"[{prev}][s{i}]xfade=transition=fade:duration={XF:g}:offset={starts[i]:.6f}[x{i}]")
        prev = f"x{i}"
    fc.append(f"[{n}:v]format=rgba[ovl]")
    fc.append(f"[{prev}][ovl]overlay=0:0:format=auto:eof_action=repeat,format=yuv420p[v]")
    return ";\n".join(fc) + "\n"


# ---------------------------------------------------------------- main


def fmt_t(t: float) -> str:
    """Seconds as m:ss."""
    return f"{int(t // 60):02d}:{int(t % 60):02d}"


def describe(sc: dict) -> str:
    """One-line summary of a scene's layout and look."""
    bits = [sc["layout"]]
    if sc["layout"] == "boxed":
        bits.append("crop=" + ":".join(map(str, sc["box"])))
    lk = sc["look"]
    bits += [k for k in ("hflip", "vflip") if lk.get(k)]
    bits += [f"{k} {lk[k]:g}" for k in ("hue", "sat", "zoom") if k in lk]
    if sc["auto_look"]:
        bits.append("(auto look for reuse)")
    return " ".join(bits)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--audio", required=True, type=Path, help="the mix audio")
    ap.add_argument("--tracklist", required=True, type=Path, help="tracklist.txt")
    ap.add_argument("--clips", required=True, type=Path, help="folder of clips")
    ap.add_argument("--map", required=True, type=Path, help="track->clip map (JSON)")
    ap.add_argument("--out", type=Path, help="final video (.mp4); not needed with --test or --dry-run")
    ap.add_argument("--work", type=Path, help="build folder (default: video-build/ beside --out or --audio)")
    ap.add_argument("--title", help="panel header (default: mix name from the tracklist)")
    ap.add_argument("--subtitle", help='panel subheader (default: "<MIX_ARTIST>  ·  <date>")')
    ap.add_argument("--test", type=float, metavar="SECONDS", help="render SECONDS per track to WORK/test-<S>s.mp4")
    ap.add_argument("--dry-run", action="store_true", help="write plan, graph and command; render nothing")
    ap.add_argument("--force", action="store_true", help="overwrite an existing --out")
    ap.add_argument("--no-hwdec", action="store_true", help="decode the units in software")
    ap.add_argument("--video-bitrate", help="output video bitrate, e.g. 1M or 1500k (default 5M)")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)  # keep progress and errors in order when piped

    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            print(f"{tool} not found on PATH", file=sys.stderr)
            return 2
    audio, tl_path, clips_dir, map_path = (p.expanduser().resolve() for p in (a.audio, a.tracklist, a.clips, a.map))
    for p in (audio, tl_path, map_path):
        if not p.is_file():
            print(f"not found: {p}", file=sys.stderr)
            return 2
    if not clips_dir.is_dir():
        print(f"not a folder: {clips_dir}", file=sys.stderr)
        return 2
    if not (a.out or a.test or a.dry_run):
        print("--out is required for a full render", file=sys.stderr)
        return 2
    out = a.out.expanduser().resolve() if a.out else None
    work = (a.work.expanduser() if a.work else (out or audio).parent / "video-build").resolve()

    header, tracks = parse_tracklist(tl_path)
    if not tracks:
        print(f"{tl_path}: no track lines (expected 'mm:ss  Artist - Title  (...)')", file=sys.stderr)
        return 2
    mix_len = probe_duration(audio)
    try:
        raw, scenes = load_map(map_path, tracks, clips_dir)
        problems = []
        for i in range(1, len(tracks)):
            if tracks[i]["t"] - tracks[i - 1]["t"] < MIN_SCENE:
                problems.append(f"track {i + 1} starts {tracks[i]['t'] - tracks[i - 1]['t']:.1f} s after track {i}")
        if mix_len - tracks[-1]["t"] < MIN_SCENE:
            problems.append(f"last track starts at {fmt_t(tracks[-1]['t'])} but the audio is {fmt_t(mix_len)} long")
        if a.test is not None and a.test < MIN_SCENE:
            problems.append(f"--test needs at least {MIN_SCENE} s per track")
        if problems:
            raise MapError("\n".join(problems))
    except MapError as e:
        print(f"map doesn't fit:\n{e}", file=sys.stderr)
        return 2

    m = re.match(r"^(.*?)\s*(\d{4}-\d{2}-\d{2})$", header)
    name, date = (m[1], m[2]) if m else (header, "")
    head = a.title or raw.get("title") or name or "Mix"
    sub = a.subtitle or raw.get("subtitle") or (ARTIST.upper() + "  ·  " + date if date else ARTIST.upper())
    meta_title = header or head

    boxes: dict[Path, tuple[int, int, int, int]] = {}
    for sc in scenes:
        if sc["crop"]:
            sc["box"] = sc["crop"]
        elif sc["fit"] == "full" and not sc["title_card"]:
            sc["box"] = (W, H, 0, 0)
        else:
            if sc["clip"] not in boxes:
                boxes[sc["clip"]] = detect_box(sc["clip"])
            sc["box"] = boxes[sc["clip"]]
        bw, bh = sc["box"][:2]
        if sc["title_card"]:
            sc["layout"] = "inset"
        elif sc["fit"] == "boxed" or (sc["fit"] == "auto" and bw * bh < 0.85 * W * H):
            sc["layout"] = "boxed"
        else:
            sc["layout"], sc["box"] = "full", (W, H, 0, 0)
        sc["unit"] = unit_path(work, sc["clip"])

    n = len(tracks)
    if a.test:
        starts = [i * a.test for i in range(n)]
        end = n * a.test
        tag = f"-test-{a.test:g}s"
        target = work / f"test-{a.test:g}s.mp4"
    else:
        starts = [0.0] + [t["t"] for t in tracks[1:]]
        end = mix_len
        tag = ""
        target = out
    durs = [(starts[i + 1] if i + 1 < n else end) - starts[i] for i in range(n)]

    print(f"{meta_title}: {n} tracks, {fmt_t(end)}{'  (test)' if a.test else ''}")
    for sc, t0, tr in zip(scenes, starts, tracks, strict=True):
        who = f"{tr['artist']} - {tr['title']}" if tr["artist"] else tr["title"]
        card = "  [title card]" if sc["title_card"] else ""
        print(f"  {sc['track']:>2}  {fmt_t(t0)}  {who[:38]:<38}  {sc['clip'].name[-28:]:<28}  {describe(sc)}{card}")
    uses = [sc["clip"] for sc in scenes]
    reused = sorted({c.name for c in uses if uses.count(c) > 1})
    if reused:
        print(f"  reused footage: {', '.join(reused)} (the rule: it has to come back unrecognizable)")

    work.mkdir(parents=True, exist_ok=True)
    ovdir = work / "ov"
    ol_path = work / f"overlay{tag}.txt"
    graph_path = work / f"graph{tag}.txt"
    ol_path.write_text(overlay_list(starts, durs, ovdir))
    graph_path.write_text(build_graph(scenes, starts))
    plan = [
        {"track": sc["track"], "start": round(t0, 3), "dur": round(d, 3), "clip": str(sc["clip"]),
         "unit": str(sc["unit"]), "layout": sc["layout"], "box": sc["box"], "look": sc["look"],
         "auto_look": sc["auto_look"], "title_card": sc["title_card"], "note": sc["note"]}
        for sc, t0, d in zip(scenes, starts, durs, strict=True)
    ]  # fmt: skip
    (work / f"plan{tag}.json").write_text(json.dumps(plan, indent=1) + "\n")

    args = ["ffmpeg", "-hide_banner", "-y", "-loglevel", "warning", "-stats"]
    for i, sc in enumerate(scenes):
        length = durs[i] + (XF if i + 1 < n else 0)
        args += [] if a.no_hwdec else ["-hwaccel", "videotoolbox"]
        args += ["-stream_loop", "-1", "-t", f"{length:.6f}", "-i", str(sc["unit"])]
    args += ["-f", "concat", "-safe", "0", "-i", str(ol_path), "-i", str(audio)]
    out_enc = list(OUT_ENC)
    if a.video_bitrate:  # e.g. 1M for cover-art videos, where 5M is wasted on a still picture
        kbps = int(a.video_bitrate.rstrip("kKmM")) * (1000 if a.video_bitrate[-1] in "mM" else 1)
        for flag, mult in (("-b:v", 1), ("-maxrate", 1.6), ("-bufsize", 2)):
            out_enc[out_enc.index(flag) + 1] = f"{int(kbps * mult)}k"
    args += ["-/filter_complex", str(graph_path), "-map", "[v]", "-map", f"{n + 1}:a", *out_enc]
    args += ["-t", f"{end:.3f}", "-movflags", "+faststart"]
    args += ["-metadata", f"title={meta_title}", "-metadata", f"artist={ARTIST}", str(target or work / "OUT.mp4")]
    (work / f"cmd{tag}.txt").write_text(shlex.join(args) + "\n")
    print(f"wrote {graph_path}, {ol_path.name}, plan{tag}.json, cmd{tag}.txt in {work}")

    if a.dry_run:
        return 0
    if target.exists() and not (a.test or a.force):
        print(f"{target} exists; pass --force to overwrite it", file=sys.stderr)
        return 2
    for clip, unit in {sc["clip"]: sc["unit"] for sc in scenes}.items():
        if not unit.exists():
            print(f"  loop unit: {clip.name}", flush=True)
            build_unit(clip, unit)
    for f in IMPACT, NARROW:
        if not Path(f).exists():
            print(f"font missing: {f}", file=sys.stderr)
            return 2
    render_overlays(Overlay(tracks, head, sub), ovdir)
    print(f"rendering {target} ({fmt_t(end)})", flush=True)
    rc = subprocess.call(args)
    if rc == 0:
        print(f"done: {target} ({probe_duration(target):.1f} s)")
    return rc


if __name__ == "__main__":
    sys.exit(main())
