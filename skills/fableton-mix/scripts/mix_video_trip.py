"""Trip video for a mix: a psychedelic GLSL world per record, every layer driven by the mix's own stems, under
mix_video.py's tracklist panel.

The mix is split into stems (htdemucs), and each frame reads the drum stem's kick, snare and hat hits, the bass
and other stems' levels, the vocal stem's onsets (in an ear-candy mix those are the ear-candy sounds) and a 64-band
spectrum. Each record in the synced-lyrics tracklist gets its own world from references/trip/worlds/ (kaleidoscopic
mycelium, a tunnel, a Julia set, a raymarched fractal field, a hyperbolic tiling ...), melting into the next at its
listed time. On top: kick punch-in, chromatic split on the ear candy, bloom, feedback trails, a ripple and hue flip on
every listed ear-candy sound, a flash on each record change, then the panel (the playing record big and bold).

usage: python mix_video_trip.py MIX.mp3 [--show SHOW.json] [--out MP4] [--no-panel]
           [--test START DUR] [--stills T,T,...] [--force]
  writes $FABLETON_MOVIES/<mp3 name> (trip).mp4 (1920x1080, 30 fps), prints YouTube timestamps, keeps its build (stems,
  features, panel states, show.json) in $FABLETON_WORK/trip/<slug>/.

The show file says which world each record gets. Without --show, one is written to the build folder (worlds and
palettes dealt out so none repeats) for editing; pass it back with --show. A section is
  {"at": "4:09", "world": "julia", "mode": 0, "palette": "gold", "feedback": 0.2, "note": "Dr. Dre - Still D.R.E."}
world = a file in references/trip/worlds/, mode = its variant (0 or 1), palette = a PALETTES name or four hex
colours, feedback = trail strength 0..0.9 (0 for "spiral", which makes its own). "events" (optional) lists extra
ear-candy times; the tracklist's "over X" entries are events already. Never give two sections the same world at the
same mode and palette in one mix.

--test renders a slice into the build folder; --stills writes a contact sheet there (one second of warm-up before
each frame, so trails exist). The GPU does the pictures; the full render runs at about realtime.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from fabpaths import ARTIST, MOVIES, REPO, WORK as _WORK  # noqa: E402

HERE = Path(__file__).resolve().parent
TRIP = HERE.parent / "references/trip"
WORK = _WORK / "trip"
DEMUCS_PY = REPO / "backend/.venv/bin/python"
W, H, FPS = 1920, 1080, 30
SR, HOP = 22050, 735                 # 30 analysis frames a second, one per video frame
CENTER = 0.42                        # picture centre right of the panel, in height units
MIN_SECTION = 12.0                   # a shorter record joins the one before it
MELT = (0.6, 1.4)                    # record change: seconds before and after the listed time
NBANDS = 64

PALETTES = {
    "mycelium": ["#12052e", "#8a2be2", "#39ff88", "#e8ff5a"],
    "saffron": ["#2a0010", "#ff2d6f", "#ff9e1b", "#ffe9a8"],
    "neon": ["#050510", "#00e5ff", "#ffffff", "#ff3ec8"],
    "acid": ["#001a14", "#00ffa3", "#d4ff00", "#ff00c8"],
    "siren": ["#0a0010", "#ff1030", "#f0f0ff", "#1840ff"],
    "gold": ["#0b0a1e", "#2b4cff", "#ffd166", "#fff4d6"],
    "steel": ["#05070a", "#2e5468", "#9fd8e8", "#e9f4ff"],
    "toxic": ["#020a02", "#2bff00", "#b3ff3b", "#00ffcc"],
    "elemental": ["#1a0500", "#ff4d00", "#00c8ff", "#e8fbff"],
    "ultraviolet": ["#07001a", "#5b00ff", "#ff00e6", "#00e1ff"],
    "candy": ["#1a0016", "#ff4fd8", "#47f5ff", "#fff36b"],
    "teal_ember": ["#021417", "#00b3a4", "#ff7a1a", "#ffd9a0"],
    "swamp": ["#040d05", "#3f7f1f", "#b8e04a", "#9a3cff"],
    "haze": ["#020803", "#1f9e4a", "#9cff9c", "#f6f0c8"],
    "jazz": ["#120a05", "#e08a2b", "#2bb3a8", "#f4e3c1"],
    "ice": ["#02060f", "#2a6cff", "#9ef0ff", "#ffffff"],
    "croc": ["#050a02", "#4a8f1a", "#e6c229", "#1a5c3a"],
    "lobster": ["#120202", "#ff3b1f", "#ff9a6b", "#2ad8ff"],
    "rbg": ["#0a0000", "#ff1a2e", "#12c94a", "#fff0c0"],
    "rainbow": ["#ff2a2a", "#ffd400", "#00e08a", "#3a6bff"],
    "cubic": ["#0a0014", "#ff00a8", "#00f0ff", "#faff00"],
    "heaven": ["#030312", "#4f7dff", "#fff1c4", "#ffb300"],
    "sunset": ["#12001f", "#7a1fff", "#ff6a00", "#ffd0a0"],
    "sauce": ["#140200", "#ff2600", "#ff8c00", "#ffe066"],
    "ember_violet": ["#08000f", "#ff3b1f", "#ffb000", "#7c4dff"],
}


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def secs(at) -> float:
    if isinstance(at, (int, float)):
        return float(at)
    parts = [float(x) for x in str(at).split(":")]
    return sum(v * 60 ** i for i, v in enumerate(reversed(parts)))


def colours(pal) -> list[tuple[float, float, float]]:
    hexes = PALETTES[pal] if isinstance(pal, str) else pal
    return [tuple(int(h.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)) for h in hexes]


# ---------------------------------------------------------------- stems and features


def stems(mp3: Path, work: Path) -> dict[str, Path]:
    """htdemucs stems of the mix, fed at half gain in float so nothing clips (scale x2 on load)."""
    sep = work / "stems/htdemucs/mix_half"
    names = ("drums", "bass", "other", "vocals")
    if all((sep / f"{n}.wav").exists() for n in names):
        return {n: sep / f"{n}.wav" for n in names}
    half = work / "mix_half.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(mp3), "-af", "volume=0.5", "-c:a", "pcm_f32le",
                    "-ar", "44100", str(half)], check=True)
    print("separating stems (htdemucs) ...", flush=True)
    subprocess.run([str(DEMUCS_PY), "-m", "demucs", "-n", "htdemucs", "-d", "mps", "--float32", "--clip-mode", "none",
                    "-o", str(work / "stems"), str(half)], check=True)
    return {n: sep / f"{n}.wav" for n in names}


def release(x: np.ndarray, tau: float) -> np.ndarray:
    """Instant attack, exponential release over tau seconds."""
    k = np.exp(-1 / (FPS * tau))
    out = np.empty_like(x)
    acc = 0.0
    for i, v in enumerate(x):
        acc = max(v, acc * k)
        out[i] = acc
    return out


def smooth(x: np.ndarray, att: float, rel: float) -> np.ndarray:
    ka, kr = np.exp(-1 / (FPS * att)), np.exp(-1 / (FPS * rel))
    out = np.empty_like(x)
    acc = float(x[0])
    for i, v in enumerate(x):
        k = ka if v > acc else kr
        acc = k * acc + (1 - k) * v
        out[i] = acc
    return out


def norm(db: np.ndarray, lo=8, hi=97) -> np.ndarray:
    a, b = np.percentile(db, lo), np.percentile(db, hi)
    return np.clip((db - a) / max(b - a, 1e-6), 0, 1)


def hits(e: np.ndarray, tau: float) -> np.ndarray:
    """Onsets of a band's energy: positive flux of its log level, scaled to its loud hits, held and released."""
    le = np.log1p(e / (np.median(e) + 1e-9))
    flux = np.maximum(np.diff(le, prepend=le[0]), 0)
    top = np.percentile(flux[flux > 0], 98) if (flux > 0).any() else 1.0
    return np.clip(release(flux / (top + 1e-9), tau), 0, 1.2)


def features(mp3: Path, work: Path) -> dict:
    """Per-frame controls from the stems, cached in features.npz."""
    cache = work / "features.npz"
    if cache.exists() and cache.stat().st_mtime > mp3.stat().st_mtime:
        return dict(np.load(cache))
    import librosa
    paths = stems(mp3, work)
    mix, _ = librosa.load(str(mp3), sr=SR, mono=True)
    n = int(np.ceil(len(mix) / HOP))
    freqs = librosa.fft_frequencies(sr=SR, n_fft=2048)

    def spec_of(y):
        return np.abs(librosa.stft(y, n_fft=2048, hop_length=HOP, center=True))[:, :n] ** 2

    def band(S, lo, hi):
        return S[(freqs >= lo) & (freqs < hi)].sum(0) + 1e-10

    def stem(name):
        y, _ = librosa.load(str(paths[name]), sr=SR, mono=True)
        return spec_of(y * 2.0)

    out = {}
    S = stem("drums")
    out["kick"] = hits(band(S, 30, 130), 0.14)
    out["snare"] = hits(band(S, 1500, 5000), 0.16)
    out["hat"] = hits(band(S, 6000, 11000), 0.07)
    S = stem("bass")
    out["bass"] = smooth(norm(10 * np.log10(band(S, 20, 400))), 0.03, 0.25)
    S = stem("other")
    out["other"] = smooth(norm(10 * np.log10(band(S, 100, 10000))), 0.05, 0.3)
    cent = (S * freqs[:, None]).sum(0) / (S.sum(0) + 1e-10)
    out["hue"] = smooth(norm(np.log2(np.maximum(cent, 50)), 5, 95), 2.0, 2.0) * 0.35
    S = stem("vocals")
    vl = band(S, 150, 8000)
    out["vox"] = smooth(norm(10 * np.log10(vl), 20, 98), 0.03, 0.2)
    out["voxhit"] = hits(vl, 0.3) * (out["vox"] > 0.15)
    S = spec_of(mix)
    out["loud"] = smooth(norm(10 * np.log10(S.sum(0) + 1e-10), 10, 98), 0.05, 0.4)
    edges = np.geomspace(40, 12000, NBANDS + 1)
    bands = np.stack([band(S, edges[i], edges[i + 1]) for i in range(NBANDS)], 1)
    bdb = 10 * np.log10(bands)
    lo, hi = np.percentile(bdb, 10, axis=0), np.percentile(bdb, 99, axis=0)
    sp = np.clip((bdb - lo) / np.maximum(hi - lo, 1e-6), 0, 1)
    k = np.exp(-1 / (FPS * 0.12))
    for i in range(1, n):
        sp[i] = np.maximum(sp[i], sp[i - 1] * k)
    out["spec"] = sp.astype(np.float32)
    out["flow"] = np.cumsum(0.35 + 0.9 * out["loud"] ** 1.5 + 0.4 * out["bass"]) / FPS
    hb = load("mix_video_headbob")
    grid = hb.beat_grid(hb.analyse(mp3, work / "beats.json")["beats"])
    t = np.arange(n) / FPS
    gap = np.mean(np.diff(grid))
    out["beatn"] = np.interp(t, grid, np.arange(len(grid)), left=np.nan, right=np.nan)
    out["beatn"] = np.where(t < grid[0], (t - grid[0]) / gap, out["beatn"])
    out["beatn"] = np.where(t > grid[-1], len(grid) - 1 + (t - grid[-1]) / gap, out["beatn"]) + 64
    out["duration"] = np.array(len(mix) / SR)
    np.savez(cache, **out)
    return out


# ---------------------------------------------------------------- the show


def entries(mp3: Path) -> list[tuple[float, str, bool]]:
    """(time, name, is_bed) for every synced-lyrics line; a bed is a record with no "  (... over X)" rider."""
    mm = load("mixtags")
    rows = []
    for ln in mm.bullets(mm.lyrics_of(mm.tags_of(mp3))).splitlines():
        m = mm.TRACK_LINE.match(ln)
        if m:
            t = int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
            rows.append((float(t), m.group(4).split("  (")[0].strip(), "  (" not in m.group(4)))
    return rows


def auto_show(mp3: Path, dur: float) -> dict:
    """One section per record, worlds and palettes dealt out without repeats (seeded by the mix name)."""
    beds = []
    for t, name, bed in entries(mp3):
        if bed and (not beds or t - beds[-1][0] >= MIN_SECTION):
            beds.append((t, name))
    if not beds or beds[0][0] > 0:
        beds.insert(0, (0.0, "intro"))
    rng = np.random.default_rng(int(hashlib.md5(mp3.stem.encode()).hexdigest()[:8], 16))
    worlds = sorted(p.stem for p in (TRIP / "worlds").glob("*.glsl"))
    deck = [w for w in rng.permutation(worlds)]
    pals = list(rng.permutation(sorted(PALETTES)))
    secs_ = []
    for i, (t, name) in enumerate(beds):
        w = deck[i % len(deck)]
        secs_.append({"at": load("mix_video_headbob").stamp(int(t)), "world": w, "mode": (i // len(deck)) % 2,
                      "palette": pals[i % len(pals)], "feedback": 0.0 if w == "spiral" else 0.25, "note": name})
    return {"sections": secs_}


def plan(mp3: Path, show: dict, dur: float) -> tuple[list[dict], np.ndarray]:
    sections = sorted(({**s, "t": secs(s["at"])} for s in show["sections"]), key=lambda s: s["t"])
    sections[0]["t"] = 0.0
    seen = set()
    for s in sections:
        if not (TRIP / "worlds" / f"{s['world']}.glsl").exists():
            sys.exit(f"show: no world {s['world']!r} in {TRIP / 'worlds'}")
        key = (s["world"], int(s.get("mode", 0)), json.dumps(s.get("palette")))
        if key in seen:
            sys.exit(f"show: {s['world']} mode {key[1]} with palette {s.get('palette')} is used twice")
        seen.add(key)
        s["colours"] = colours(s.get("palette", "acid"))
    ev = [t for t, _, bed in entries(mp3) if not bed] + [secs(t) for t in show.get("events", [])]
    return sections, np.unique(np.asarray(ev, dtype=float))


# ---------------------------------------------------------------- GPU


class Renderer:
    """moderngl passes: world(s) -> melt -> post (with last frame) -> panel; reads back RGB rows top first."""

    def __init__(self, panel: bool):
        import moderngl
        self.mgl = moderngl
        self.ctx = ctx = moderngl.create_standalone_context(require=330)
        self.common = (TRIP / "common.glsl").read_text()
        self.vbo = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4").tobytes())
        self.progs: dict = {}

        def target(mip=False, dtype="f2"):
            tex = ctx.texture((W, H), 4, dtype=dtype)
            tex.repeat_x = tex.repeat_y = False
            tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR if mip else moderngl.LINEAR, moderngl.LINEAR)
            return tex, ctx.framebuffer(color_attachments=[tex])

        self.a, self.fa = target()
        self.b, self.fb = target()
        self.m, self.fm = target(mip=True)
        self.post = [target(), target()]
        self.out, self.fo = target(dtype="f1")
        self.spec = ctx.texture((NBANDS, 1), 1, dtype="f4")
        self.spec.repeat_x = False
        self.panel = ctx.texture((W, H), 4)
        self.panel_file = None
        self.panel_on = 1.0 if panel else 0.0
        self.i = 0
        for _, f in self.post:
            f.clear()

    def prog(self, name: str):
        if name not in self.progs:
            path = TRIP / "worlds" / f"{name}.glsl" if (TRIP / "worlds" / f"{name}.glsl").exists() else TRIP / f"{name}.glsl"
            src = self.common + "\n" + path.read_text()
            if path.parent.name == "worlds":
                src += ("\nvoid main() { vec2 uv = gl_FragCoord.xy / uRes; "
                        "vec2 p = (gl_FragCoord.xy * 2.0 - uRes) / uRes.y - uCenter; "
                        "fragColor = vec4(max(scene(uv, p), 0.0), 1.0); }\n")
            prog = self.ctx.program(vertex_shader="#version 330\nin vec2 p;\nvoid main() { gl_Position = vec4(p, 0.0, 1.0); }",
                                    fragment_shader=src)
            self.progs[name] = (prog, self.ctx.vertex_array(prog, [(self.vbo, "2f", "p")]))
        return self.progs[name]

    def draw(self, name: str, fbo, u: dict, tex: dict) -> None:
        prog, vao = self.prog(name)
        for k, v in u.items():
            if k in prog:
                prog[k].value = v
        for unit, (k, t) in enumerate(tex.items()):
            if k in prog:
                t.use(location=unit)
                prog[k].value = unit
        fbo.use()
        vao.render(self.mgl.TRIANGLE_STRIP)

    def set_panel(self, path: str | None) -> None:
        if path and path != self.panel_file:
            im = Image.open(path).convert("RGBA").resize((W, H), Image.LANCZOS)
            self.panel.write(im.tobytes())
            self.panel_file = path

    def frame(self, u: dict, cur: dict, prev_sec: dict | None, k: float) -> bytes:
        self.spec.write(u.pop("spec").tobytes())
        last = self.post[self.i % 2][0]
        base = {**u, "uRes": (W, H)}
        textures = {"uSpec": self.spec, "uPrev": last}
        self.draw(cur["world"], self.fa, {**base, "uMode": float(cur.get("mode", 0)), "uPal": cur["colours"]}, textures)
        if prev_sec is not None and k < 1.0:
            self.draw(prev_sec["world"], self.fb,
                      {**base, "uMode": float(prev_sec.get("mode", 0)), "uPal": prev_sec["colours"]}, textures)
            self.draw("trans", self.fm, {**base, "uK": k, "uPal": cur["colours"]}, {"uA": self.a, "uB": self.b})
        else:
            self.fm.use()
            self.ctx.copy_framebuffer(self.fm, self.fa)
        self.m.build_mipmaps()
        fb = cur.get("feedback", 0.25)
        if prev_sec is not None and k < 1.0:
            fb = fb * k + prev_sec.get("feedback", 0.25) * (1 - k)
        tex, fbo = self.post[(self.i + 1) % 2]
        self.draw("post", fbo, {**base, "uFeedback": fb}, {"uScene": self.m, "uPrev": last})
        self.draw("final", self.fo, {"uRes": (W, H), "uPanelOn": self.panel_on}, {"uPost": tex, "uPanel": self.panel})
        self.i += 1
        return self.fo.read(components=3, alignment=1)


# ---------------------------------------------------------------- frames


def smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def uniforms(f: dict, t: float, events: np.ndarray, starts: np.ndarray, dur: float, panel: bool) -> dict:
    i = min(int(round(t * FPS)), len(f["kick"]) - 1)
    past = events[events <= t]
    ev = float(np.exp(-(t - past[-1]) / 0.35)) if len(past) else 0.0
    ch = starts[(starts > 0) & (starts <= t)]
    flash = float(np.exp(-(t - ch[-1]) / 0.18)) if len(ch) else 0.0
    fade = min(1.0, t / 1.0, max(0.0, (dur - t) / 2.5))
    return {"uT": t, "uFlow": float(f["flow"][i]), "uBeatN": float(f["beatn"][i]), "uKick": float(f["kick"][i]),
            "uSnare": float(f["snare"][i]), "uHat": float(f["hat"][i]), "uBass": float(f["bass"][i]),
            "uOther": float(f["other"][i]), "uVox": float(f["vox"][i]), "uVoxHit": float(f["voxhit"][i]),
            "uLoud": float(f["loud"][i]), "uHue": float(f["hue"][i]), "uEvent": ev, "uFlash": flash, "uFade": fade,
            "uCenter": (CENTER if panel else 0.0, 0.0), "spec": f["spec"][i]}


def section_at(sections: list[dict], t: float) -> tuple[dict, dict | None, float]:
    """The world playing at t, the one it is melting from (if any), and the melt's progress."""
    starts = [s["t"] for s in sections]
    j = int(np.searchsorted(starts, t + MELT[0], side="right")) - 1
    j = max(j, 0)
    if j == 0:
        return sections[0], None, 1.0
    k = smoothstep((t - (starts[j] - MELT[0])) / (MELT[0] + MELT[1]))
    return sections[j], (sections[j - 1] if k < 1.0 else None), k


def encode(out: Path, audio: list[str], title: str | None) -> subprocess.Popen:
    meta = ["-metadata", f"title={title}", "-metadata", f"artist={ARTIST}"] if title else []
    return subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         *audio, "-map", "0:v", *(["-map", "1:a", "-c:a", "aac", "-b:a", "320k"] if audio else ["-an"]),
         "-map_chapters", "-1", *meta,
         "-vf", "scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=pc:out_range=tv,format=yuv420p,"
                "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv",
         "-c:v", "h264_videotoolbox", "-b:v", "14M", "-maxrate", "20M", "-bufsize", "28M", "-profile:v", "high",
         "-g", str(2 * FPS), "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mp3", type=Path)
    ap.add_argument("--show", type=Path, help="show JSON (default: the build folder's show.json, written if missing)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--no-panel", action="store_true", help="full-frame picture, no tracklist")
    ap.add_argument("--show-upcoming", action="store_true",
                    help="list every track in the panel (default: only the playing one and the ones before it)")
    ap.add_argument("--test", type=float, nargs=2, metavar=("START", "DUR"), help="render a slice into the build folder")
    ap.add_argument("--stills", help="comma-separated times: a contact sheet in the build folder instead of a video")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    mp3 = a.mp3.expanduser().resolve()
    hb = load("mix_video_headbob")
    work = WORK / load("mixtags").slug(mp3.stem)
    work.mkdir(parents=True, exist_ok=True)
    out = (a.out or MOVIES / f"{mp3.stem} (trip).mp4").expanduser()
    if a.test:
        out = work / f"test-{a.test[0]:g}-{a.test[1]:g}.mp4"
    elif out.exists() and not (a.force or a.stills):
        sys.exit(f"{out} exists; pass --force to overwrite it")

    f = features(mp3, work)
    dur = float(f["duration"])
    show_path = a.show or work / "show.json"
    if not show_path.exists():
        show_path.write_text(json.dumps(auto_show(mp3, dur), indent=1))
        print(f"wrote {show_path}: edit it and pass it back with --show", flush=True)
    sections, events = plan(mp3, json.loads(show_path.read_text()), dur)
    starts = np.array([s["t"] for s in sections])
    panel = not a.no_panel
    head, sub, rows = hb.tracklist(mp3)
    yt = "".join(f"{hb.stamp(t, youtube=True)} {n}\n" for t, n in rows)
    (work / "timestamps.txt").write_text(yt)
    files, pstarts = [None], [0.0]
    if panel:
        files, pstarts, _ = hb.panel_states(head, sub, rows, work, dur, hide_upcoming=not a.show_upcoming)
        # rows listed at the same second (a record and its first ear candy) take turns instead of dissolving at once
        step = load("mix_video").STEPS + 1
        full = pstarts[0]
        for k in range(1, len(pstarts), step):
            shift = max(0.0, full + 1.5 - pstarts[k])
            pstarts[k:k + step] = [s + shift for s in pstarts[k:k + step]]
            full = pstarts[k + step - 1]
    pstarts = np.asarray(pstarts)
    gl = Renderer(panel)

    def render(t: float) -> bytes:
        gl.set_panel(str(files[int(np.searchsorted(pstarts, t, side="right")) - 1]) if panel else None)
        cur, prev, k = section_at(sections, t)
        return gl.frame(uniforms(f, t, events, starts, dur, panel), cur, prev, k)

    if a.stills:
        ts = [float(x) for x in a.stills.split(",")]
        tiles = []
        for t in ts:
            for w in np.arange(max(0.0, t - 1.0), t, 1 / FPS):
                render(float(w))
            im = Image.frombytes("RGB", (W, H), render(t))
            im.save(work / f"still-{t:g}.png")
            cur, _, _ = section_at(sections, t)
            tile = im.resize((640, 360), Image.LANCZOS)
            ImageDraw.Draw(tile).text((8, 336), f"{hb.stamp(int(t))}  {cur['world']} {cur.get('mode', 0)} "
                                      f"{cur.get('palette')}", fill=(255, 255, 255),
                                      font=ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 16))
            tiles.append(tile)
        cols = min(3, len(tiles))
        sheet = Image.new("RGB", (640 * cols, 360 * ((len(tiles) + cols - 1) // cols)))
        for i, tile in enumerate(tiles):
            sheet.paste(tile, (640 * (i % cols), 360 * (i // cols)))
        sheet.save(work / "stills.png")
        print(f"done: {work / 'stills.png'}")
        return

    t0, span = a.test if a.test else (0.0, dur)
    n = int(np.ceil(span * FPS))
    print(f"{mp3.name}: {dur / 60:.1f} min, {len(sections)} worlds, {len(events)} ear-candy events"
          f"{'' if panel else ', no panel'} -> {out}", flush=True)
    audio = ["-ss", f"{t0:.3f}", "-t", f"{n / FPS:.3f}", "-i", str(mp3)]
    enc = encode(out, audio, head if not a.test else None)
    for i in range(n):
        enc.stdin.write(render(t0 + i / FPS))
        if i % (FPS * 60) == 0:
            print(f"  {hb.stamp(int(t0 + i / FPS))} / {hb.stamp(int(t0 + span))}", flush=True)
    enc.stdin.close()
    if enc.wait():
        sys.exit("ffmpeg failed")
    print(f"done: {out}\nYouTube timestamps ({work / 'timestamps.txt'}):\n{yt}", end="")


if __name__ == "__main__":
    main()
