"""Word timestamps for vocal stems with faster-whisper, to find hooks, verses and who is on them. Needs the `words`
extra. words.json = {name: [[word, start s, end s], ...]}; times are in the record's own vocal stem."""
from __future__ import annotations

import subprocess

import numpy as np

from .project import Mix


def _model():
    from faster_whisper import WhisperModel

    try:
        import torch

        if torch.cuda.is_available():
            return WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")
    except ImportError:
        pass
    return WhisperModel("large-v3-turbo", device="cpu", compute_type="int8")


def transcribe(mix: Mix, only=None, log=print) -> dict:
    words = mix.load("words.json")
    names = only or list(mix.beds) + list(mix.plan.get("TRACKS", {}))
    todo = [n for n in names if n not in words]
    if not todo:
        return words
    m = _model()
    for n in todo:
        path = str(mix.lib.stem_dir(mix.track_id(n)) / "vocals.wav")
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                             capture_output=True, check=True).stdout
        segs, _ = m.transcribe(np.frombuffer(raw, np.float32), language="en", word_timestamps=True,
                               condition_on_previous_text=False, vad_filter=False)
        words[n] = [(w.word.strip(), round(w.start, 3), round(w.end, 3)) for s in segs for w in (s.words or [])]
        log(f"{n}: {len(words[n])} words")
        mix.save("words.json", words)
    return words


def show(mix: Mix, name: str, gap: float = 0.8, log=print) -> None:
    """Print a record's words as lines (a new line after a gap), with start times, to pick hooks from."""
    ws = mix.load("words.json").get(name, [])
    line, t0, last = [], None, -9.0
    for w, a, b in ws:
        if a - last > gap and line:
            log(f"{t0:7.2f}  {' '.join(line)}")
            line = []
        if not line:
            t0 = a
        line.append(w)
        last = b
    if line:
        log(f"{t0:7.2f}  {' '.join(line)}")
