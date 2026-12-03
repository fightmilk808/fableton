"""A tiny synthetic Fableton library: three records with known tempos, built from clicks and tones, so grids, joins
and tempo glides can be checked against ground truth without any music."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from fableton_engine import dsp

SR = dsp.SR
RECORDS = {  # name: (id, bpm, first downbeat s, bars, root Hz)
    "alpha": (1, 120.0, 0.50, 48, 55.0),
    "bravo": (2, 120.0, 0.25, 48, 61.7),
    "charlie": (3, 126.0, 0.40, 48, 49.0),
}


def _record(bpm, first, bars, root, seed):
    rng = np.random.default_rng(seed)
    beat = 60 / bpm
    n = int((first + bars * 4 * beat + 2.0) * SR)
    t = np.arange(n) / SR
    drums, bass, other, vocals = (np.zeros(n, np.float32) for _ in range(4))
    kick_len, hat_len = int(0.12 * SR), int(0.03 * SR)
    kt = np.arange(kick_len) / SR
    kick = (np.sin(2 * np.pi * (50 + 80 * np.exp(-kt * 30)) * kt) * np.exp(-kt * 18)).astype(np.float32)
    hat = (rng.standard_normal(hat_len) * np.exp(-np.arange(hat_len) / SR * 120)).astype(np.float32) * 0.25
    for k in range(bars * 8):
        i = int((first + k * beat / 2) * SR)
        if k % 2 == 0:
            drums[i:i + kick_len] += kick[: n - i]
        drums[i:i + hat_len] += dsp.hpf(np.stack([hat, hat], 1), 6000)[:, 0][: n - i]
    bass += (0.3 * np.sin(2 * np.pi * root * t)).astype(np.float32) * (t > first)
    other += (0.08 * np.sin(2 * np.pi * root * 4 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * t / (8 * beat)))).astype(np.float32)
    for bar in range(4, bars, 4):  # a sung tone on the first two beats of every 4th bar
        i = int((first + (bar - 1) * 4 * beat) * SR)
        L = int(2 * beat * SR)
        tone = 0.2 * np.sin(2 * np.pi * root * 8 * np.arange(L) / SR) * np.hanning(L)
        vocals[i:i + L] += tone[: n - i].astype(np.float32)
    return {k: np.stack([v, v], 1) for k, v in (("drums", drums), ("bass", bass), ("other", other), ("vocals", vocals))}


@pytest.fixture(scope="session")
def library(tmp_path_factory) -> Path:
    repo = tmp_path_factory.mktemp("repo")
    (repo / "data" / "stems").mkdir(parents=True)
    db = sqlite3.connect(repo / "data" / "fableton.db")
    db.execute("create table tracks (id integer primary key, artist text, title text, bpm real, camelot text, "
               "stems_dir text, content_hash text, stems_state text, analysis_state text, path text)")
    for seed, (name, (tid, bpm, first, bars, root)) in enumerate(RECORDS.items()):
        d = repo / "data" / "stems" / f"hash{tid}"
        d.mkdir()
        for k, x in _record(bpm, first, bars, root, seed).items():
            dsp.save_wav(str(d / f"{k}.wav"), x)
        db.execute("insert into tracks values (?,?,?,?,?,?,?,?,?,?)",
                   (tid, "Test", name.title(), bpm, "8A", f"data/stems/hash{tid}", f"hash{tid}", "ready", "ready", ""))
    db.commit()
    return repo


def write_beats(mix_dir: Path):
    """Ground-truth beats in place of beat_this (no model download in tests)."""
    (mix_dir / "beats").mkdir(exist_ok=True)
    for name, (_, bpm, first, bars, _) in RECORDS.items():
        beat = 60 / bpm
        b = [first + k * beat for k in range(bars * 4)]
        json.dump({"beats": b, "downbeats": b[::4]}, open(mix_dir / "beats" / f"{name}.json", "w"))
