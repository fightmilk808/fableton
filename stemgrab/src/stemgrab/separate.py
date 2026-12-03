"""Demucs htdemucs_ft: one track in, four WAV stems out, on whatever GPU this machine has."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from stemgrab.output import STEM_LABELS

Runner = Callable[..., subprocess.CompletedProcess]

MODEL = "htdemucs_ft"
DEVICES = ("mps", "cuda", "cpu")


class SeparateError(RuntimeError):
    """Demucs failed or left a stem out."""


def pick_device(torch_module: Any = None) -> str:
    """"cuda" with an NVIDIA GPU, "mps" on Apple Silicon, otherwise "cpu".

    Args:
        torch_module: `torch`, or a stand-in in tests. Imported here when not given.
    """
    if torch_module is None:
        import torch as torch_module
    if torch_module.cuda.is_available():
        return "cuda"
    mps = getattr(torch_module.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def build_command(src: Path, out_dir: Path, device: str) -> list[str]:
    """The demucs call: four stems from htdemucs_ft, written as `<out_dir>/htdemucs_ft/<stem>.wav`."""
    return [sys.executable, "-m", "demucs", "-n", MODEL, "-d", device, "--filename", "{stem}.{ext}", "-o", str(out_dir), str(src)]


def separate(src: Path, out_dir: Path, device: str, runner: Runner = subprocess.run) -> dict[str, Path]:
    """Split `src` into stems; Demucs's progress shows on the terminal.

    Returns:
        {"Vocals": wav, "Drums": wav, "Bass": wav, "Other": wav}, in that order.

    Raises:
        SeparateError: demucs could not start, failed, or a stem is missing.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        result = runner(build_command(src, out_dir, device))
    except OSError as e:
        raise SeparateError(f"Could not start demucs: {e}") from None
    if result.returncode != 0:
        raise SeparateError(f"demucs exited with code {result.returncode} (its output is above)")
    produced = out_dir / MODEL
    stems = {label: produced / f"{label.lower()}.wav" for label in STEM_LABELS}
    missing = [label for label, path in stems.items() if not path.exists()]
    if missing:
        raise SeparateError(f"demucs produced no {', '.join(missing)} stem")
    return stems
