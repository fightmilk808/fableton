"""Stretch a slice of a stem to an exact number of samples at the session tempo, with an optional pitch shift, and cache the result.

Rubber Band (through `pedalboard`) does the stretching with call A of docs/measurements.md section 6, chosen by ear; every stem but the
vocals runs it without formant preservation, which does nothing without a pitch shift and, with one, keeps a lone tone from losing up to
30 dB (10.7 dB at 1 kHz) but a real stem under 2 dB (section 10). Its output overshoots full scale, so cached loops are 32-bit float WAV
and are never clipped.

Rubber Band R3 cannot hit the ratio it is asked for: it realises one of a staircase of ratios about 0.4 percent apart, then pedalboard
cuts or pads the result to the expected length, so the content drifts up to 0.2 percent from the grid (docs/measurements.md section 9).
So a stretch is made in three steps: stretch the loop with its own tail in front and its own head behind, at the plain ratio; resample
by the small error measured once per (ratio, shift, settings) with a probe; and cut the loop out of the middle. The loop then lands on
the grid, at the price of a pitch error as large as the ratio error.

Part of the way into a long call the timing jumps a step: 2**21 input frames in at 0 semitones, and with a pitch shift as soon as 2**20
frames in at some ratios. So a call is never given that many frames, and a loop too long for one call is stretched in pieces (see
`MAX_CALL_FRAMES` and `MAX_SHIFTED_CALL_FRAMES`).
"""

from __future__ import annotations

import contextlib
import functools
import logging
import math
import os
import threading
import uuid
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pedalboard
import soundfile as sf
import soxr

from fableton.library.slices import CHANNELS, SR

log = logging.getLogger(__name__)

WORKERS = 4  # one per stem of a deck; `time_stretch` releases the GIL, so threads run in parallel (docs/measurements.md section 6)
# soxr 1.1.0 crashes the whole process (SIGSEGV in `soxr_create`) when two threads call `soxr.resample` at once, as the four stems of a
# deck do. So that one call is made a thread at a time; `time_stretch`, where the time goes, stays parallel.
_SOXR_LOCK = threading.Lock()

# Call A from docs/measurements.md section 6: Rubber Band R3 with every keyword at its pedalboard 0.9.26 default.
# `stretch_factor` and `pitch_shift_in_semitones` are added per call.
CALL_A = dict(
    high_quality=True,
    transient_mode="crisp",
    transient_detector="compound",
    retain_phase_continuity=True,
    use_long_fft_window=None,
    use_time_domain_smoothing=False,
    preserve_formants=True,
)
# Formant preservation does nothing without a pitch shift. With one it takes up to 30 dB off a lone tone (10.7 dB at 1 kHz) but under 2 dB
# off a real stem (docs/measurements.md section 10), so it is kept for the vocals, where it protects the timbre, and dropped for the rest by ruling.
CALL_A_NO_FORMANTS = {**CALL_A, "preserve_formants": False}

HEAD_FRAMES = 8192  # the loop's own tail goes this far in front of it, for Rubber Band's start-up to run on
PAD_FRACTION = 0.02  # the loop's own head goes behind it, this share of the loop plus PAD_FRAMES, so a stretch that runs long loses nothing
PAD_FRAMES = 8192
NEAR_UNITY_FRAMES = 32  # an unshifted source this close to the wanted length is cut or padded, not stretched
# Rubber Band's timing steps to a different ratio part of the way into a long call, wherever in the loop the content sits, and the
# straight-line correction cannot follow it. The steps seen sit at about 2**20, 1.5 x 2**20 and 2**21 input frames, and which comes
# first depends on the pitch shift (2**21 and 1.5 x 2**20 were found in review, 2**20 in the scan that followed; docs/measurements.md
# section 9):
# - At 0 semitones, 2**21 frames in: confirmed on ratios 1.05, 0.74, 0.92 and 1.40, where the line fitted below it is left within one
#   click of 2**21, and on none of the 37 ratios from 0.70 to 1.42 before it.
# - With a shift it can come sooner. Of 545 pairs scanned (43 ratios from 0.70 to 1.42, 20 shifts from -12 to +12), 34 first leave their
#   line about 1.5 x 2**20 frames in (the step fitted at 1,567,650 to 1,575,980) and 9 about 2**20 frames in (1,044,810 to 1,048,140),
#   all but one of them with a downward shift. None of the 545 leaves its line before that.
# A call's input is its head pad, the piece and its tail pad, and it stays 8192 frames under the first step it could meet: 2**21 with no
# shift, 2**20 with any shift, up or down. With a shift the audio that is kept ends a tail pad (8192 frames and 2 percent) before the
# end of its call, so over 30,000 frames short of the earliest step fitted. A loop too long for one call is stretched in pieces.
BEND_FRAMES = 1 << 21
SHIFTED_BEND_FRAMES = 1 << 20
MAX_CALL_FRAMES = BEND_FRAMES - 8192  # the most input frames one call to Rubber Band is given at 0 semitones: 2,088,960
MAX_SHIFTED_CALL_FRAMES = SHIFTED_BEND_FRAMES - 8192  # and the most with a pitch shift: 1,040,384
# Output frames (5 ms) of the sum-to-one crossfade at a join. Of the four fades asked for in review (93 ms sum to one, 93 ms and 20 ms equal
# power, this one), measured on 80 joins in real stems, it has the smallest worst case over 40 ms and 10 ms windows together (section 9).
JOIN_FRAMES = 220
CUT_SEARCH = 22050  # a join may move this far from where it falls, to the quietest spot
PROBE_FRAMES = 9 * SR  # the timing probe: a click train this long; 6 s let one ratio in 73 break 88 samples, 12 s gains nothing (section 9)
PROBE_SPACING = 6000  # frames between clicks in the probe
PROBE_BURST = 200  # frames in one click
# What a legitimate fit looks like, from 418 probes (19 ratios, 11 shifts from -7 to +7, formants on and off; docs/measurements.md section 9).
# A probe outside these was misread, not measured, and is not trusted.
MAX_RATIO_ERROR = 0.004  # the staircase is 0.4 percent wide so 0.2 percent is the most a plain fit shows; the most seen was 0.26 percent
MAX_SPREAD = 600  # frames from the earliest to the latest click about the fitted line; the most seen was 292, at -7 semitones
MAX_SHIFT_ERROR = 500  # frames the fitted start may be from where the request puts it; the most seen was 197
# The first detection window is 0.4 x PROBE_SPACING / ratio each way and must still hold the last click, which has drifted by up to
# MAX_RATIO_ERROR x PROBE_FRAMES / ratio frames: PROBE_FRAMES x MAX_RATIO_ERROR must stay under 0.4 x PROBE_SPACING.
assert PROBE_FRAMES * MAX_RATIO_ERROR < 0.4 * PROBE_SPACING


class StretchError(Exception):
    """The loop could not be made; the message says why in one line."""


class Timing(NamedTuple):
    """How Rubber Band really maps input frames to output frames at one ratio and pitch shift.

    Attributes:
        slope: Output frames per input frame. It would be `1 / ratio` if Rubber Band hit the ratio it was asked for.
        shift: Output frame where the first frame of the loop lands, counting from the start of the output (which begins `HEAD_FRAMES`
            of audio before the loop).
    """

    slope: float
    shift: float


def session_bars(track_bpm: float, tempo: float, slice_bars: int = 8) -> int:
    """How many session bars to stretch a `slice_bars` slice over: `slice_bars`, half of it or double it, whichever needs the least stretch.

    The stretch is judged on a log scale, so slowing to 0.7 and speeding up to 1.4 count the same. A tie keeps `slice_bars`.

    Raises:
        StretchError: a tempo is not positive, or `slice_bars` is below 1.
    """
    if track_bpm <= 0 or tempo <= 0:
        raise StretchError("Tempo must be positive")
    if slice_bars < 1:
        raise StretchError(f"A slice has at least one bar, got {slice_bars}")
    candidates = [n for n in (slice_bars, slice_bars // 2, slice_bars * 2) if n >= 1]
    return min(candidates, key=lambda n: abs(math.log2(slice_bars * tempo / (n * track_bpm))))


def loop_path(cache_dir: Path, phrase_index: int, stem: str, bar: int, pitch: int, bars: int = 8) -> Path:
    """Where the cached loop for a phrase and stem lives: `bar` is the session bar length in samples and `pitch` the shift in semitones.

    Eight-bar loops keep the short name; other lengths carry their bar count, as `slices.slice_path` does.
    """
    suffix = "" if bars == 8 else f"-{bars}b"
    return cache_dir / f"loop-{phrase_index}{suffix}-{stem}-{bar}-{pitch}.wav"


def _one_line(err: Exception) -> str:
    return " ".join(str(err).split())


def _read(src: Path) -> np.ndarray:
    """The samples of `src` as float32 `(n, 2)`, a mono file becoming two equal channels.

    Raises:
        StretchError: `src` is missing, unreadable, empty, not 44.1 kHz, or has more than two channels.
    """
    if not src.exists():
        raise StretchError(f"File not found: {src.name}")
    try:
        audio, sr = sf.read(src, dtype="float32", always_2d=True)
    except (sf.SoundFileError, OSError) as err:
        raise StretchError(f"Could not read {src.name}: {_one_line(err)}") from err
    if sr != SR:
        raise StretchError(f"{src.name} is {sr} Hz, not {SR} Hz")
    if len(audio) == 0:
        raise StretchError(f"{src.name} is empty")
    if audio.shape[1] == 1:
        return np.repeat(audio, CHANNELS, axis=1)
    if audio.shape[1] != CHANNELS:
        raise StretchError(f"{src.name} has {audio.shape[1]} channels, not 1 or 2")
    return audio


def _fit(audio: np.ndarray, n: int) -> np.ndarray:
    """Exactly `n` frames: the tail cut off, or silence added after it."""
    if len(audio) >= n:
        return audio[:n]
    return np.vstack([audio, np.zeros((n - len(audio), CHANNELS), dtype=np.float32)])


def _write(dst: Path, audio: np.ndarray) -> None:
    """Write `dst` as a 32-bit float WAV through a temporary name beside it, so a half-written loop is never visible under `dst`."""
    tmp = dst.with_name(f".{dst.name}.{uuid.uuid4().hex}.tmp")
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        sf.write(tmp, np.ascontiguousarray(audio), SR, format="WAV", subtype="FLOAT")
        os.replace(tmp, dst)
    except (sf.SoundFileError, OSError) as err:
        raise StretchError(f"Could not write {dst.name}: {_one_line(err)}") from err
    finally:
        with contextlib.suppress(OSError):  # gone already after a successful rename
            tmp.unlink()


def _padding(frames: int) -> tuple[int, int]:
    """How many frames of the loop's own audio go in front of a loop of `frames` frames, and how many behind."""
    return HEAD_FRAMES, math.ceil(PAD_FRACTION * frames) + PAD_FRAMES


@functools.cache
def _probe_signal(frames: int, spacing: int, head: int, tail: int) -> tuple[np.ndarray, np.ndarray]:
    """A stereo train of noise-burst clicks `spacing` frames apart that goes on `head` frames before and `tail` after `frames` frames.

    The train is shaped like a loop stretched with its own audio around it. Returns the signal and the frame each click inside the
    `frames` starts on, counted from the first of them.
    """
    rng = np.random.default_rng(3)
    burst = (rng.uniform(-1, 1, PROBE_BURST) * np.exp(-np.arange(PROBE_BURST) / 40) * 0.8).astype(np.float32)
    inside = np.arange(0, frames - PROBE_BURST, spacing)
    every = np.arange(-(head // spacing) * spacing, frames + tail - PROBE_BURST, spacing)
    mono = np.zeros(head + frames + tail, dtype=np.float32)
    for start in every:
        mono[head + start : head + start + PROBE_BURST] = burst
    return np.stack([mono, mono]), inside


def _onsets(heard: np.ndarray, centres: np.ndarray, half: int) -> np.ndarray:
    """The frame each click starts on: the first frame within `half` of its expected `centres` that reaches 30 percent of the window's peak.

    A click whose window is silent comes back as NaN.
    """
    found = np.full(len(centres), np.nan)
    for i, centre in enumerate(centres):
        centre = int(round(centre))
        low = max(0, centre - half)
        window = np.abs(heard[low : centre + half])
        if window.size and window.max() > 1e-4:
            found[i] = low + int(np.argmax(window >= 0.3 * window.max()))
    return found


def _line(starts: np.ndarray, found: np.ndarray) -> tuple[float, float, float]:
    """The slope of the best line through the clicks, the shift that centres the clicks' errors about it (so the worst click is as close
    as it can be), and the spread of those errors from the earliest to the latest click."""
    ok = ~np.isnan(found)
    if ok.sum() < 0.9 * len(found):
        raise StretchError(f"only {ok.sum()} of {len(found)} clicks came out")
    slope = float(np.polyfit(starts[ok], found[ok], 1)[0])
    error = found[ok] - slope * starts[ok]
    return slope, float((error.max() + error.min()) / 2), float(error.max() - error.min())


def _measure(ratio: float, semitones: int, call: dict) -> Timing:
    """Stretch a click train with `call` at `ratio` and `semitones` and find where Rubber Band really put the clicks.

    Raises:
        StretchError: Rubber Band fails, or the clicks do not come out where a stretch could have put them.
    """
    head, tail = _padding(PROBE_FRAMES)
    probe, starts = _probe_signal(PROBE_FRAMES, PROBE_SPACING, head, tail)
    try:
        heard = np.asarray(pedalboard.time_stretch(probe, SR, stretch_factor=ratio, pitch_shift_in_semitones=semitones, **call))[0]
    except (RuntimeError, ValueError) as err:
        raise StretchError(_one_line(err)) from err
    half = max(50, int(0.4 * PROBE_SPACING / ratio))  # wide enough to catch a click that has drifted, too narrow to reach its neighbour
    slope, shift, _ = _line(starts, _onsets(heard, (head + starts) / ratio, half))
    slope, shift, spread = _line(starts, _onsets(heard, slope * starts + shift, min(half, 400)))  # again, with the windows on the fitted line
    if abs(slope * ratio - 1) > MAX_RATIO_ERROR:
        raise StretchError(f"the ratio came out {abs(slope * ratio - 1):.2%} out")
    if spread > MAX_SPREAD:
        raise StretchError(f"the clicks wander by {spread:.0f} frames about a straight line")
    if abs(shift - head / ratio) > MAX_SHIFT_ERROR:
        raise StretchError(f"the start came out {abs(shift - head / ratio):.0f} frames from where it should be")
    return Timing(slope, shift)


class _Slot:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.timing: Timing | None = None


_slots: dict[tuple[float, int, bool], _Slot] = {}
_slots_lock = threading.Lock()


def _timing(ratio: float, semitones: int, call: dict) -> Timing:
    """The timing of `call` at `ratio` and `semitones`, measured once per process and reused.

    Four stems asking at the same moment share one probe: the first measures while the others wait on the slot for that key. A probe
    that fails or comes out implausible is not kept: a warning is logged and this call gets the timing of a Rubber Band that hits
    every ratio exactly, which is no correction.
    """
    key = (ratio, semitones, call["preserve_formants"] if semitones else True)  # formants are not touched without a shift
    with _slots_lock:
        slot = _slots.setdefault(key, _Slot())
    with slot.lock:
        if slot.timing is None:
            try:
                slot.timing = _measure(ratio, semitones, call)
            except StretchError as err:
                log.warning(
                    "Could not measure Rubber Band's timing at ratio %s, %+d semitones: %s; stretching without a correction",
                    ratio, semitones, err,
                )
                return Timing(1 / ratio, HEAD_FRAMES / ratio)
        return slot.timing


def _call_for(stem: str) -> dict:
    """The Rubber Band settings for `stem`: call A for the vocals, call A without formant preservation for the rest."""
    return CALL_A if stem == "vocals" else CALL_A_NO_FORMANTS


def _render(audio: np.ndarray, lo: int, hi: int, ratio: float, semitones: int, call: dict, timing: Timing, grid: float) -> np.ndarray:
    """The stretch of loop frames `lo` to `hi`, starting at the output frame input frame `lo` belongs on.

    The frames go to Rubber Band with the loop's own audio in front and behind them (the loop wraps, so `lo` and `hi` may reach past
    either end of `audio`), so the start-up and the run-out of the stretch fall on audio that is not part of the result, which is cut
    from the middle after the small resample that puts it on the grid.
    """
    head, tail = _padding(hi - lo)
    around = np.ascontiguousarray(audio[np.arange(lo - head, hi + tail) % len(audio)].T)
    stretched = pedalboard.time_stretch(around, SR, stretch_factor=ratio, pitch_shift_in_semitones=semitones, **call)
    heard = np.asarray(stretched, dtype=np.float32).T
    if abs(grid - 1) > 1e-9:
        with _SOXR_LOCK:
            heard = soxr.resample(np.ascontiguousarray(heard), SR, SR * grid, quality="VHQ")
    return heard[max(round(grid * timing.shift), 0) :]


def _quietest(audio: np.ndarray, near: int, radius: int, width: int) -> int:
    """The frame within `radius` of `near` at the middle of the quietest `width` frames, where a join will be heard least."""
    low, high = max(near - radius, width), min(near + radius, len(audio) - width)
    energy = np.concatenate([[0.0], np.cumsum(np.sum(audio[low - width // 2 : high + width // 2].astype(np.float64) ** 2, axis=1))])
    centres = np.arange(width // 2, width // 2 + high - low)
    return low + int(np.argmin(energy[centres + width // 2] - energy[centres - width // 2]))


def _call_frames(window: int) -> int:
    """The input frames of the call to Rubber Band for `window` frames of loop: the head pad, the window and the tail pad."""
    head, tail = _padding(window)
    return head + window + tail


def _half_join(frames: int, n_samples: int) -> int:
    """Input frames either side of a join that both pieces go on for: enough to cover the crossfade in the output, and two frames of rounding."""
    return math.ceil((JOIN_FRAMES / 2 + 2) * frames / n_samples)


def _max_call(semitones: int) -> int:
    """The most input frames one call to Rubber Band is given: fewer with a pitch shift, whose timing can step earlier into a call."""
    return MAX_SHIFTED_CALL_FRAMES if semitones else MAX_CALL_FRAMES


def _piece_count(frames: int, n_samples: int, semitones: int) -> int:
    """The fewest equal pieces that keep every call to Rubber Band within the limit for `semitones`; 1 when the whole loop fits in one call.

    A piece's call has to hold the piece, as far as a join may move (`CUT_SEARCH`) and as far as the piece goes on past it, at both ends.
    One call holds a loop of up to 2,031,937 frames at 0 semitones and up to 1,003,921 with a pitch shift. A 16-bar slice is
    169,344,000 / BPM frames, so it goes in one piece above about 83 BPM, or about 169 BPM with a shift; 8 bars above about 42, or
    about 84 with a shift; 32 bars above about 167, and never with a shift.
    """
    limit = _max_call(semitones)
    if _call_frames(frames) <= limit:
        return 1
    reach = 2 * (CUT_SEARCH + _half_join(frames, n_samples))
    pieces = 2
    while _call_frames(math.ceil(frames / pieces) + reach) > limit:
        pieces += 1
        if pieces > 1000:
            raise StretchError(f"A loop of {frames} frames is too long to stretch")
    return pieces


def _stretch(audio: np.ndarray, n_samples: int, semitones: int, call: dict = CALL_A) -> np.ndarray:
    """`audio` stretched to `n_samples` frames and shifted by `semitones`, with the content on the grid; `call`, then a small resample.

    A loop too long for one call to Rubber Band (`MAX_CALL_FRAMES`, or `MAX_SHIFTED_CALL_FRAMES` when there is a pitch shift) is
    stretched in pieces. Each join is moved to the quietest spot near where it falls, each piece is stretched with the loop's own audio
    on both sides of its ends, and the pieces are crossfaded over `JOIN_FRAMES` output frames, the same frames for the piece that ends
    and the piece that begins, with gains that add up to one.
    """
    frames = len(audio)
    ratio = round(frames / n_samples, 9)  # the key of the timing; the stretch is asked for the same figure
    timing = _timing(ratio, semitones, call)
    grid = n_samples / (frames * timing.slope)  # the resample that turns Rubber Band's real ratio into the one wanted; within 0.2 percent of 1
    pieces = _piece_count(frames, n_samples, semitones)
    if pieces == 1:
        return _fit(_render(audio, 0, frames, ratio, semitones, call, timing, grid), n_samples)
    half = _half_join(frames, n_samples)
    width = max(round(JOIN_FRAMES * frames / n_samples), 2)  # the join's fade, in input frames, is the stretch of audio to keep quietest
    cuts = [0] + [_quietest(audio, round(k * frames / pieces), CUT_SEARCH, width) for k in range(1, pieces)] + [frames]
    joins = [round(cut * n_samples / frames) for cut in cuts]  # the output frame each cut belongs on
    rise = np.sin(np.pi / 2 * (np.arange(JOIN_FRAMES) + 0.5) / JOIN_FRAMES) ** 2
    out = np.zeros((n_samples, CHANNELS), dtype=np.float32)
    for k in range(pieces):
        lo = cuts[k] - (half if k else 0)
        hi = cuts[k + 1] + (half if k < pieces - 1 else 0)
        start = round(lo * n_samples / frames)
        piece = _fit(_render(audio, lo, hi, ratio, semitones, call, timing, grid), round(hi * n_samples / frames) - start)
        weight = np.ones(len(piece), dtype=np.float32)
        if k:  # nothing of this piece before its join, then the fade in
            fade_in = joins[k] - JOIN_FRAMES // 2 - start
            weight[:fade_in] = 0
            weight[fade_in : fade_in + JOIN_FRAMES] = rise
        if k < pieces - 1:  # the fade out over the very frames the next piece fades in over, then nothing
            fade_out = joins[k + 1] - JOIN_FRAMES // 2 - start
            weight[fade_out : fade_out + JOIN_FRAMES] = 1 - rise
            weight[fade_out + JOIN_FRAMES :] = 0
        out[start : start + len(piece)] += piece * weight[:, None]
    return out


def stretch_loop(src: Path, dst: Path, n_samples: int, semitones: int = 0, stem: str = "mix") -> Path:
    """Write `dst`: `src` stretched to exactly `n_samples` frames and shifted by `semitones`, as a 32-bit float stereo 44.1 kHz WAV.

    A source within `NEAR_UNITY_FRAMES` of `n_samples` and with no shift is not stretched: its tail is cut or padded with silence.
    Otherwise the content lands on the grid, `frames / n_samples` of the way along the loop. With no shift every click is within 88
    samples (71 at the worst measured) at any ratio `session_bars` gives, for slices up to 32 bars. With a shift there is no such
    guarantee: the error grows with its size and is worse downward, and the measured worst on 8-bar and 16-bar slices was 91 at +3
    (16 bars), 90 at -3 (8 bars), 236 at -5 (16 bars) and 263 at -7 (8 bars) (docs/measurements.md section 9 has the figures). To get
    there, Rubber Band's real ratio is measured with a click-train probe, once per ratio, shift and settings in the process (the first
    loop takes about 0.4 s longer), and the result is resampled by the difference, so the pitch is off by that difference: 4.5 cents
    at the most measured, 6.9 cents (0.4 percent) at the most the check on the probe lets through. If the probe goes wrong the loop
    is stretched without the correction and a warning is logged. A loop too long for one call to Rubber Band is stretched in pieces
    joined by a 5 ms crossfade: with no shift that is a 16-bar slice of a track under about 83 BPM, and with one a 16-bar slice under
    about 169 BPM or an 8-bar slice under about 84. Nothing is clipped or normalised.

    Args:
        src: A 44.1 kHz WAV (or anything soundfile reads), mono or stereo.
        dst: Where to write; its folder is made if needed.
        n_samples: Frames wanted, at least 1.
        semitones: Pitch shift made in the same pass as the stretch.
        stem: Which stem this is. Only `vocals` keeps formants when shifted (call A as it stands); every other stem uses call A with
            `preserve_formants=False`, which does the same without a shift.

    Raises:
        StretchError: `n_samples` is not positive, `src` cannot be used, or the stretch or the write fails.
    """
    if n_samples <= 0:
        raise StretchError(f"Loop length must be positive, got {n_samples} samples")
    audio = _read(src)
    if semitones == 0 and abs(len(audio) - n_samples) <= NEAR_UNITY_FRAMES:
        audio = _fit(audio, n_samples)
    else:
        try:
            audio = _stretch(audio, n_samples, semitones, _call_for(stem))
        except (RuntimeError, ValueError) as err:
            raise StretchError(f"Could not stretch {src.name}: {_one_line(err)}") from err
    _write(dst, audio)
    return dst


def _fresh(src: Path, dst: Path) -> bool:
    """True when `dst` exists and was written after `src` last changed."""
    try:
        return dst.stat().st_mtime_ns > src.stat().st_mtime_ns
    except OSError:
        return False


def stretch_many(jobs: list[tuple[Path, Path, int, int, str]]) -> list[Path]:
    """Run `stretch_loop(*job)` for every job at once on `WORKERS` threads and return the destinations in job order.

    A job whose `dst` exists and is newer than its `src` is already done and is skipped. If jobs fail, the others still finish and
    the first failure in job order is raised.

    Raises:
        StretchError: from the first failing job.
    """
    todo = [job for job in jobs if not _fresh(job[0], job[1])]
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(stretch_loop, *job) for job in todo]
    for future in futures:  # leaving the `with` waited for every job; this raises the first failure in job order
        future.result()
    return [job[1] for job in jobs]


def prune_loops(cache_dirs: Iterable[Path], keep: set[Path]) -> int:
    """Delete the `loop-*.wav` files directly inside `cache_dirs` that are not in `keep`; return how many went.

    Nothing else is touched: other files, subfolders and folders that do not exist are left alone, and so is a folder or file that cannot be looked at (one warning for each folder, nothing raised). Paths are compared as given.
    """
    removed = 0
    for folder in cache_dirs:
        try:
            if not folder.is_dir():
                continue
            found = list(folder.glob("loop-*.wav"))
        except OSError as err:  # a folder that cannot be looked into is left as it is: pruning is never what stops a restore
            log.warning("Not pruning %s: %s", folder, err)
            continue
        warned = False
        for path in found:
            if path in keep:
                continue
            try:
                if not path.is_file():
                    continue
                path.unlink()
            except FileNotFoundError:
                continue
            except OSError as err:
                if not warned:
                    log.warning("Not pruning some loops in %s: %s", folder, err)
                    warned = True
                continue
            removed += 1
    return removed
