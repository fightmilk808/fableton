"""Deterministic, musical reference audio for analysis tests.

Kick on every beat, snare on 2 and 4, hats on offbeats, a bass note and chord stab per
bar, in a chosen key, after an optional pad intro. Written as 44.1 kHz stereo WAV.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100


def _hz(pitch_class: int, octave: int = 2) -> float:
    midi = 12 * (octave + 1) + pitch_class
    return 440.0 * 2 ** ((midi - 69) / 12)


def make_reference(
    path: Path,
    bpm: float = 128.0,
    tonic: int = 0,
    mode: str = "major",
    bars: int = 16,
    intro_beats: int = 0,
    sr: int = SR,
    stereo: bool = True,
) -> dict:
    """Render the reference and return {'path', 'music_start_s', 'duration_s'}."""
    beat = 60.0 / bpm
    intro_s = intro_beats * beat
    dur = intro_s + bars * 4 * beat + 0.5
    n = int(dur * sr)
    t = np.arange(n) / sr
    out = np.zeros(n)
    third = 2 ** (4 / 12) if mode == "major" else 2 ** (3 / 12)
    root = _hz(tonic, 2)
    chord = (root * 4, root * 4 * third, root * 6)
    if intro_s > 0:
        pad = sum(np.sin(2 * np.pi * f * t) for f in chord) * 0.04
        out += pad * (t < intro_s)
    rng = np.random.default_rng(7)
    for b in range(bars * 4):
        s = intro_s + b * beat
        i = int(s * sr)
        L = int(0.25 * sr)
        tt = np.arange(L) / sr
        out[i : i + L] += np.sin(2 * np.pi * (150 * np.exp(-tt * 18) + 45) * tt) * np.exp(-tt * 9) * 0.9
        j = int((s + beat / 2) * sr)
        H = int(0.04 * sr)
        out[j : j + H] += rng.normal(0, 0.08, H) * np.exp(-np.arange(H) / sr * 120)
        if b % 4 in (1, 3):
            S_ = int(0.15 * sr)
            out[i : i + S_] += rng.normal(0, 0.25, S_) * np.exp(-np.arange(S_) / sr * 35)
        if b % 4 == 0:
            B = int(beat * 2 * sr)
            tb = np.arange(B) / sr
            out[i : i + B] += np.sin(2 * np.pi * root * tb) * 0.35 * np.exp(-tb * 1.5)
        C = int(beat * 0.5 * sr)
        tc = np.arange(C) / sr
        out[i : i + C] += sum(np.sin(2 * np.pi * f * tc) for f in chord) * 0.07 * np.exp(-tc * 6)
        # fifth and tonic arpeggio on beats 2-4 to make the key unambiguous
        if b % 4:
            A = int(beat * 0.4 * sr)
            ta = np.arange(A) / sr
            f = (root * 4, root * 6, root * 8)[b % 3]
            out[i : i + A] += np.sin(2 * np.pi * f * ta) * 0.08 * np.exp(-ta * 5)
    out = np.clip(out, -1, 1)
    data = np.stack([out, out], axis=1) if stereo else out
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, data, sr)
    return {"path": path, "music_start_s": intro_s, "duration_s": dur}
