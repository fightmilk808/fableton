"""Beats and downbeats with beat_this (CPJKU). Needs the `beats` extra (torch + beat_this)."""
from __future__ import annotations

import json
import os


def device() -> str:
    """cuda, then Apple's mps, then cpu; FABLETON_DEVICE overrides."""
    if os.environ.get("FABLETON_DEVICE"):
        return os.environ["FABLETON_DEVICE"]
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


_model = None


def track(path: str) -> dict:
    """{"beats": [s...], "downbeats": [s...]} for one audio file."""
    global _model
    if _model is None:
        from beat_this.inference import File2Beats

        _model = File2Beats(checkpoint_path="final0", device=device(), dbn=False)
    beats, downs = _model(path)
    return {"beats": [float(b) for b in beats], "downbeats": [float(d) for d in downs]}


def track_to(path: str, out: str) -> dict:
    if os.path.exists(out):
        return json.load(open(out))
    r = track(path)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(r, open(out, "w"))
    return r
