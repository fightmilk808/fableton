"""Optional harmonic and melodic analysis pass.

Runs after stems are ready. Stores compact JSON on the track row so the
stem-mix skill can use real chord progressions and melody contours.

Dependencies (add to pyproject.toml when promoting from sketch):
    madmom
    basic-pitch

Usage (manual, for now):
    from fableton.library.harmonic import analyze_harmonic
    analyze_harmonic(track_id, stems_dir)

The results are written to new columns if they exist, or can be printed
for inspection.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _load_stem(stems_dir: Path, stem: str) -> Path | None:
    """Return the path to a stem wav if it exists."""
    p = stems_dir / f"{stem}.wav"
    return p if p.exists() else None


def chords_from_other(other_wav: Path) -> list[dict[str, Any]]:
    """madmom DeepChroma chord recognition on the Other stem.

    Returns a list of {"start": float, "end": float, "label": str}.
    """
    try:
        from madmom.audio.chroma import DeepChromaProcessor
        from madmom.features.chords import DeepChromaChordRecognitionProcessor
        from madmom.processors import SequentialProcessor
    except ImportError:
        return [{"error": "madmom not installed"}]

    proc = SequentialProcessor([
        DeepChromaProcessor(),
        DeepChromaChordRecognitionProcessor(),
    ])
    raw = proc(str(other_wav))
    # raw is structured array of (start, end, label)
    return [
        {"start": float(start), "end": float(end), "label": str(label)}
        for start, end, label in raw
    ]


def melody_from_vocals(vocals_wav: Path) -> list[dict[str, Any]]:
    """basic-pitch transcription of the Vocals stem.

    Returns a compact list of note events.
    """
    try:
        from basic_pitch.inference import predict
    except ImportError:
        return [{"error": "basic-pitch not installed"}]

    _, _, note_events = predict(str(vocals_wav))
    # note_events is list of (start, end, pitch, amplitude, pitch_bend)
    out = []
    for start, end, pitch, amp, _bend in note_events:
        out.append({
            "start": round(float(start), 3),
            "end": round(float(end), 3),
            "pitch": int(pitch),
            "amp": round(float(amp), 3),
        })
    return out


def analyze_harmonic(track_id: int, stems_dir: Path) -> dict[str, Any]:
    """Run both analyses and return a summary dict.

    Callers can persist the JSON into the tracks table.
    """
    result: dict[str, Any] = {"track_id": track_id, "chords": [], "melody": []}

    other = _load_stem(stems_dir, "other")
    if other:
        result["chords"] = chords_from_other(other)
    else:
        result["chords"] = [{"error": "other.wav missing"}]

    vocals = _load_stem(stems_dir, "vocals")
    if vocals:
        result["melody"] = melody_from_vocals(vocals)
    else:
        result["melody"] = [{"error": "vocals.wav missing"}]

    # Compact summary useful for the mix skill
    result["summary"] = {
        "chord_count": len([c for c in result["chords"] if "label" in c]),
        "melody_note_count": len([n for n in result["melody"] if "pitch" in n]),
        "unique_chords": sorted({c["label"] for c in result["chords"] if "label" in c}),
    }
    return result


def persist_example(result: dict[str, Any], path: Path) -> None:
    """Write the JSON somewhere for inspection (sketch helper)."""
    path.write_text(json.dumps(result, indent=2))
