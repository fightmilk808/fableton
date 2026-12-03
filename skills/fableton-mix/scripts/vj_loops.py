"""Render one VJ loop per track, each one unique against every loop rendered before.

A loop is 32 beats (8 bars) at the track's tempo, so it lands on the same phrase length the
mix uses. Each frame is a sum of sine waves whose phase advances by a whole number of cycles
over the loop, so the last frame joins the first with no seam.

Visual material is generated from parameters, not footage, so "no reuse" can be checked:
every new loop's parameter signature is compared with all loops in the ledger, and a loop
too close to an earlier one is re-rolled. Run with the backend venv (it has numpy):

    backend/.venv/bin/python vj_loops.py --tracklist data/mixes/2026-10-11/tracklist.json \
        --out data/vj/2026-10-11
"""

from __future__ import annotations

import argparse
import colorsys
import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np

from fabpaths import DATA  # noqa: E402
FPS = 30
BEATS_PER_LOOP = 32
MAX_TERMS = 5
MIN_DISTANCE = 0.9  # on the normalised signature; below this, a loop counts as a reuse
FAMILIES = ("interference", "rings", "plasma")


def rng_for(seed: int):
    return np.random.default_rng(seed)


def sample_terms(rng, family: str) -> list[dict]:
    """Each term is one sine wave: spatial frequency (kx, ky, or radial f) and a loop-cycle m."""
    terms = []
    for _ in range(MAX_TERMS if family == "plasma" else rng.integers(3, MAX_TERMS)):
        m = int(rng.choice([-3, -2, -1, 1, 2, 3]))
        phi = float(rng.uniform(0, 1))
        if family == "interference":
            kx, ky = int(rng.integers(-4, 5)), int(rng.integers(-4, 5))
            if kx == 0 and ky == 0:
                kx = 1
            terms.append({"kind": "wave", "kx": kx, "ky": ky, "m": m, "phi": phi})
        elif family == "rings":
            cx, cy = float(rng.uniform(-0.6, 0.6)), float(rng.uniform(-0.6, 0.6))
            terms.append({"kind": "ring", "f": int(rng.integers(3, 11)), "cx": cx, "cy": cy, "m": m, "phi": phi})
        else:  # plasma: mixes waves and rings
            if rng.random() < 0.5:
                kx, ky = int(rng.integers(-3, 4)), int(rng.integers(-3, 4))
                if kx == 0 and ky == 0:
                    ky = 2
                terms.append({"kind": "wave", "kx": kx, "ky": ky, "m": m, "phi": phi})
            else:
                terms.append({"kind": "ring", "f": int(rng.integers(2, 8)), "cx": float(rng.uniform(-0.8, 0.8)), "cy": float(rng.uniform(-0.8, 0.8)), "m": m, "phi": phi})
    return terms


def palette(rng) -> list[tuple[float, float, float]]:
    h0 = float(rng.uniform(0, 1))
    h1 = (h0 + float(rng.uniform(1 / 6, 1 / 2))) % 1.0
    h2 = (h0 + float(rng.uniform(1 / 2, 5 / 6))) % 1.0
    stops = []
    for h in (h0, h1, h2):
        r, g, b = colorsys.hsv_to_rgb(h, float(rng.uniform(0.6, 1.0)), 1.0)
        stops.append((r, g, b))
    return stops


def signature(family: str, terms: list[dict], stops) -> list[float]:
    """Fixed-length vector used for the reuse check. Zero-padded to MAX_TERMS terms."""
    fam = [1.0 if family == f else 0.0 for f in FAMILIES]
    hues = []
    for r, g, b in stops:
        h, _, _ = colorsys.rgb_to_hsv(r, g, b)
        hues += [math.cos(2 * math.pi * h), math.sin(2 * math.pi * h)]
    vals = []
    for t in terms:
        vals += [
            t.get("kx", t.get("f", 0)) / 8.0,
            t.get("ky", 0) / 8.0,
            t["m"] / 3.0,
            t["phi"],
            t.get("cx", 0.0),
            t.get("cy", 0.0),
            1.0 if t["kind"] == "ring" else 0.0,
        ]
    vals += [0.0] * (MAX_TERMS * 7 - len(vals))
    return fam + hues + vals


def distance(a: list[float], b: list[float]) -> float:
    return float(np.linalg.norm(np.array(a) - np.array(b)))


def term_args(terms, w: int, h: int) -> list[tuple[dict, np.ndarray]]:
    """Precompute each term's spatial argument once; only the loop phase changes per frame."""
    ys = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
    xs = np.linspace(-1 * w / h, 1 * w / h, w, dtype=np.float32)[None, :]
    out = []
    for t in terms:
        if t["kind"] == "wave":
            arg = 2 * math.pi * (t["kx"] * xs + t["ky"] * ys)
        else:
            arg = 2 * math.pi * t["f"] * np.sqrt((xs - t["cx"]) ** 2 + (ys - t["cy"]) ** 2)
        out.append((t, arg.astype(np.float32)))
    return out


def render_frame(targs, i: int, n_frames: int, stops, shape) -> np.ndarray:
    """One frame as uint8 RGB. Phase advances by whole cycles over the loop, so frame n == frame 0."""
    acc = np.zeros(shape, dtype=np.float32)
    for t, arg in targs:
        acc += np.sin(arg + 2 * math.pi * (t["m"] * i / n_frames + t["phi"]))
    acc /= max(1, len(targs))
    scalar = 0.5 + 0.5 * np.clip(acc * 1.8, -1, 1)  # 0..1
    s = np.array(stops, dtype=np.float32)
    u = scalar[..., None]
    lo = s[0] * (1 - np.clip(u * 2, 0, 1)) + s[1] * np.clip(u * 2, 0, 1)
    hi = s[1] * (1 - np.clip(u * 2 - 1, 0, 1)) + s[2] * np.clip(u * 2 - 1, 0, 1)
    rgb = np.where(u < 0.5, lo, hi)
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def write_mp4(terms, n_frames: int, w: int, h: int, stops, out: Path) -> None:
    """Stream frames into ffmpeg one at a time; the loop is never held in memory."""
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", "-an", str(out),
    ]
    targs = term_args(terms, w, h)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for i in range(n_frames):
            proc.stdin.write(render_frame(targs, i, n_frames, stops, (h, w)).tobytes())
    finally:
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed writing {out}")


def unique_loop(track_id: int, mix_seed: int, ledger: list[dict]) -> tuple[str, list[dict], list[tuple], list[float], int]:
    """Roll parameters until the signature is far from every loop already in the ledger."""
    for attempt in range(60):
        digest = hashlib.sha256(f"{mix_seed}:{track_id}:{attempt}".encode()).digest()
        rng = rng_for(int.from_bytes(digest[:8], "little"))
        family = FAMILIES[int(rng.integers(0, len(FAMILIES)))]
        terms = sample_terms(rng, family)
        stops = palette(rng)
        sig = signature(family, terms, stops)
        if all(distance(sig, prev["sig"]) >= MIN_DISTANCE for prev in ledger):
            return family, terms, stops, sig, attempt
    raise RuntimeError(f"track {track_id}: no unique loop after 60 tries; widen the parameter ranges")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracklist", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ledger", default=str(DATA / "vj" / "ledger.json"))
    ap.add_argument("--size", default="720x1280")  # vertical 9:16 by default
    args = ap.parse_args()

    tracklist = json.loads(Path(args.tracklist).read_text())
    mix_id, mix_seed = tracklist["mix_id"], int(tracklist["seed"])
    w, h = (int(x) for x in args.size.split("x"))

    ledger_path = Path(args.ledger)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger = json.loads(ledger_path.read_text())["loops"] if ledger_path.exists() else []

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for t in tracklist["tracks"]:
        bpm = float(t["bpm"])
        seconds = BEATS_PER_LOOP * 60.0 / bpm
        n = round(seconds * FPS)
        family, terms, stops, sig, attempt = unique_loop(t["id"], mix_seed, ledger)
        path = out_dir / f"{t['id']:03d}.mp4"
        write_mp4(terms, n, w, h, stops, path)
        ledger.append({"mix_id": mix_id, "track_id": t["id"], "family": family, "sig": sig,
                       "file": str(path), "loop_seconds": round(n / FPS, 4), "rerolls": attempt})
        ledger_path.write_text(json.dumps({"loops": ledger}, indent=1))
        print(f"#{t['id']:<3} {family:<13} {n/FPS:6.3f}s  {bpm:.2f} BPM  rerolls {attempt}  -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
