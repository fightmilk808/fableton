"""Full-track analysis: tempo, downbeats, key, phrases, peaks."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from fableton.library.camelot import camelot_of, fold_bpm
from fableton.library.phrases import phrase_boundaries

SR = 44100
MIN_SECONDS = 1.0
PEAK_BUCKETS = 2048
STEADY_TOLERANCE = 0.08
DOWNBEAT_RMS_RATIO = 0.5

# Krumhansl-Schmuckler key profiles.
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


@dataclass
class AnalysisResult:
    bpm: float | None
    key_name: str | None
    camelot: str | None
    key_confidence: float
    first_downbeat_s: float | None
    phrases_s: list[float]
    peaks: bytes
    note: str | None = None
    bpm_candidates: list[float] = field(default_factory=list)


def decode_mono(path: Path, sr: int = SR) -> np.ndarray:
    """Decode any audio file to mono float32 at `sr` with ffmpeg."""
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(sr), "-"],
        capture_output=True,
    )
    if out.returncode != 0:
        raise RuntimeError(out.stderr.decode(errors="replace").strip() or f"ffmpeg failed on {path.name}")
    return np.frombuffer(out.stdout, dtype=np.float32)


def peaks_of(samples: np.ndarray, buckets: int = PEAK_BUCKETS) -> bytes:
    """Max-abs per bucket as float32 bytes, for the waveform."""
    if samples.size == 0:
        return np.zeros(buckets, dtype=np.float32).tobytes()
    size = max(1, int(np.ceil(samples.size / buckets)))
    padded = np.zeros(size * buckets, dtype=np.float32)
    padded[: samples.size] = np.abs(samples[: size * buckets])
    return padded.reshape(buckets, size).max(axis=1).astype(np.float32).tobytes()


_beat_lock = threading.Lock()
_beat_model = None


def _beat_tracker():
    global _beat_model
    with _beat_lock:
        if _beat_model is None:
            from beat_this.inference import Audio2Beats

            _beat_model = Audio2Beats(checkpoint_path="final0", device="cpu", dbn=False)
        return _beat_model


def track_beats(samples: np.ndarray, sr: int = SR) -> tuple[np.ndarray, np.ndarray]:
    """Beat and downbeat times in seconds from beat_this."""
    beats, downbeats = _beat_tracker()(samples, sr)
    return np.asarray(beats, dtype=float), np.asarray(downbeats, dtype=float)


def steady_bpm(beats: np.ndarray) -> float | None:
    """Tempo from a line fit over the longest run of steady beat intervals."""
    if beats.size < 4:
        return None
    iv = np.diff(beats)
    med = float(np.median(iv))
    if med <= 0:
        return None
    ok = np.abs(iv - med) <= STEADY_TOLERANCE * med
    best_start, best_len, start = 0, 0, None
    for i, flag in enumerate(np.append(ok, False)):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start > best_len:
                best_start, best_len = start, i - start
            start = None
    if best_len < 3:
        return 60.0 / med
    run = beats[best_start : best_start + best_len + 1]
    slope = np.polyfit(np.arange(run.size), run, 1)[0]
    return 60.0 / slope if slope > 0 else None


def first_downbeat(samples: np.ndarray, downbeats: np.ndarray, bpm: float, sr: int = SR) -> float | None:
    """First downbeat whose bar RMS reaches half the median bar RMS."""
    if downbeats.size == 0:
        return None
    bar = int(60.0 / bpm * 4 * sr)
    rms = []
    for d in downbeats:
        a = int(d * sr)
        seg = samples[a : a + bar]
        rms.append(float(np.sqrt(np.mean(seg**2))) if seg.size else 0.0)
    rms_arr = np.array(rms)
    median = float(np.median(rms_arr[rms_arr > 0])) if np.any(rms_arr > 0) else 0.0
    if median <= 0:
        return float(downbeats[0])
    for d, r in zip(downbeats, rms_arr):
        if r >= DOWNBEAT_RMS_RATIO * median:
            return float(d)
    return float(downbeats[0])


def detect_key(samples: np.ndarray, sr: int = SR) -> tuple[str, str, float] | None:
    """Krumhansl-Schmuckler over a mean chroma CQT: (key name, camelot, confidence)."""
    import librosa

    if samples.size < sr:
        return None
    # Drums smear the low octaves across pitch classes, so keep the harmonic part
    # and start the CQT at C2: on a kick-heavy C major reference the raw chroma
    # reads as C minor, the filtered one as C major.
    harmonic = librosa.effects.harmonic(samples, margin=4)
    chroma = librosa.feature.chroma_cqt(y=harmonic, sr=sr, hop_length=4096, fmin=librosa.note_to_hz("C2"), n_octaves=6)
    mean = chroma.mean(axis=1)
    if not np.any(mean > 0):
        return None
    best = (-2.0, 0, "major")
    for tonic in range(12):
        for mode, profile in (("major", _MAJOR), ("minor", _MINOR)):
            score = float(np.corrcoef(mean, np.roll(profile, tonic))[0, 1])
            if score > best[0]:
                best = (score, tonic, mode)
    name, code = camelot_of(best[1], best[2])
    return name, code, max(0.0, min(1.0, best[0]))


def bar_rms_from(samples: np.ndarray, first_db: float, bpm: float, duration_s: float, sr: int = SR) -> list[float]:
    bar = 60.0 / bpm * 4
    out: list[float] = []
    t = first_db
    while t + bar <= duration_s + 1e-6:
        seg = samples[int(t * sr) : int((t + bar) * sr)]
        out.append(float(np.sqrt(np.mean(seg**2))) if seg.size else 0.0)
        t += bar
    return out


def analyze_file(path: Path) -> AnalysisResult:
    """Analyze one file end to end. Never raises on odd audio; sets `note` instead."""
    samples = decode_mono(path)
    duration = samples.size / SR
    peaks = peaks_of(samples)
    if duration < MIN_SECONDS:
        return AnalysisResult(None, None, None, 0.0, None, [0.0], peaks, note="Too short to analyze")
    if float(np.max(np.abs(samples))) < 1e-4:
        return AnalysisResult(None, None, None, 0.0, None, [0.0], peaks, note="Silent audio")
    beats, downbeats = track_beats(samples)
    bpm = steady_bpm(beats)
    key = detect_key(samples)
    key_name, camelot, conf = key if key else (None, None, 0.0)
    if bpm is None:
        return AnalysisResult(None, key_name, camelot, conf, None, [0.0], peaks, note="No steady beat found")
    candidates = sorted({round(bpm, 2), round(bpm / 2, 2), round(bpm * 2, 2)})
    chosen = fold_bpm(bpm)
    first_db = first_downbeat(samples, downbeats, chosen)
    if first_db is None:
        first_db = float(beats[0]) if beats.size else 0.0
    phrases = phrase_boundaries(first_db, chosen, duration, bar_rms_from(samples, first_db, chosen, duration))
    return AnalysisResult(round(chosen, 2), key_name, camelot, conf, round(first_db, 4), phrases, peaks, None, candidates)


def run_analyze_job(conn: sqlite3.Connection, track_id: int, peaks_dir: Path) -> None:
    """Analyze a track row and persist the result; failures land in `error`."""
    row = conn.execute("select id, path, content_hash from tracks where id = ?", (track_id,)).fetchone()
    if row is None:
        return
    conn.execute("update tracks set analysis_state = 'running' where id = ?", (track_id,))
    try:
        path = Path(row["path"])
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path.name}")
        result = analyze_file(path)
        peaks_dir.mkdir(parents=True, exist_ok=True)
        peaks_path = peaks_dir / f"{row['content_hash']}.bin"
        peaks_path.write_bytes(result.peaks)
        conn.execute(
            """update tracks set bpm = ?, key_name = ?, camelot = ?, first_downbeat_s = ?, phrase_s = ?,
               beat_grid = ?, peaks_path = ?, analysis_state = 'ready', error = ?,
               updated_at = strftime('%Y-%m-%dT%H:%M:%fZ','now') where id = ?""",
            (
                result.bpm,
                result.key_name,
                result.camelot,
                result.first_downbeat_s,
                json.dumps(result.phrases_s),
                json.dumps({"candidates": result.bpm_candidates}),
                str(peaks_path),
                result.note,
                track_id,
            ),
        )
    except Exception as e:  # noqa: BLE001 - a job must record any failure
        conn.execute("update tracks set analysis_state = 'failed', error = ? where id = ?", (str(e)[:500], track_id))
