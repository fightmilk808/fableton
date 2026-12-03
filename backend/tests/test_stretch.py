"""Rubber Band stretch to an exact sample count, and the loop cache around it.

Most tests stand in for Rubber Band with `exact_rubber_band`, a plain resample that has perfect timing, because what they check is
this module's behaviour (which call it makes, how often it probes, where it cuts), not Rubber Band's. The grid tests, the pitch
test, the sustained-audio join test and the shifted long-loop test run the real one.
"""

import logging
import math
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pedalboard
import pytest
import soundfile as sf
import soxr

from fableton.engine import stretch
from fableton.engine.mixer import bar_samples
from fableton.engine.stretch import WORKERS, StretchError, Timing, loop_path, prune_loops, session_bars, stretch_loop, stretch_many

SR = 44100
STEMS = ("vocals", "drums", "bass", "other")

# Call A, as written in docs/measurements.md section 6, minus the two arguments that change per call.
CALL_A = dict(
    high_quality=True,
    transient_mode="crisp",
    transient_detector="compound",
    retain_phase_continuity=True,
    use_long_fft_window=None,
    use_time_domain_smoothing=False,
    preserve_formants=True,
)
CALL_A_NO_FORMANTS = {**CALL_A, "preserve_formants": False}


def write(path: Path, audio: np.ndarray, sr: int = SR, subtype: str = "FLOAT") -> Path:
    sf.write(path, audio, sr, subtype=subtype)
    return path


def noise(frames: int, seed: int = 1) -> np.ndarray:
    return (np.random.default_rng(seed).uniform(-0.5, 0.5, (frames, 2))).astype(np.float32)


def clicks(bpm: float, bars: int = 8) -> np.ndarray:
    """Stereo noise-burst clicks, one on every beat of `bars` bars at `bpm`: `bars * bar_samples(bpm)` frames."""
    n = bars * bar_samples(bpm)
    rng = np.random.default_rng(3)
    burst = (rng.uniform(-1, 1, 200) * np.exp(-np.arange(200) / 40) * 0.8).astype(np.float32)
    mono = np.zeros(n, dtype=np.float32)
    for k in range(bars * 4):
        i = round(k * bar_samples(bpm) / 4)
        mono[i : i + 200] += burst
    return np.column_stack([mono, mono])


def onsets(mono: np.ndarray, expected: list[int], half_window: int = 2000) -> list[int]:
    """The first sample of each click: where the signal first reaches 30 percent of the loudest sample near `expected`."""
    found = []
    for e in expected:
        lo = max(0, e - half_window)
        seg = np.abs(mono[lo : e + half_window])
        found.append(lo + int(np.argmax(seg >= 0.3 * seg.max())))
    return found


def read(path: Path) -> np.ndarray:
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    assert sr == SR
    return data


@pytest.fixture(autouse=True)
def fresh_timings():
    """Rubber Band's measured timing is cached per process; every test measures for itself."""
    stretch._slots.clear()
    yield
    stretch._slots.clear()


@pytest.fixture
def flat_timing(monkeypatch):
    """Rubber Band taken to hit every ratio exactly, so a test that stands in for it needs no timing probe."""
    monkeypatch.setattr(stretch, "_timing", lambda ratio, semitones, call: Timing(1 / ratio, 0.0))


class Call(NamedTuple):
    """What the stand-in for Rubber Band was asked: the audio, the sample rate, the keyword arguments, and whether it was the timing probe."""

    x: np.ndarray
    sr: int
    kwargs: dict
    probe: bool


class Calls(list):
    @property
    def probes(self):
        return [c for c in self if c.probe]

    @property
    def loops(self):
        return [c for c in self if not c.probe]


@pytest.fixture
def exact_rubber_band(monkeypatch):
    """Replace `pedalboard.time_stretch` with a plain resample, which puts every frame exactly where the ratio says. Returns the calls."""
    calls = Calls()
    lock = threading.Lock()

    def fake(x, sr, **kwargs):
        with lock:
            calls.append(Call(x, sr, kwargs, x.shape[1] > stretch.PROBE_FRAMES))
        with stretch._SOXR_LOCK:  # soxr crashes the process when two threads call it at once, and stretch_many runs this on four
            return soxr.resample(np.ascontiguousarray(x.T), sr, sr / kwargs["stretch_factor"], quality="HQ").T

    monkeypatch.setattr(pedalboard, "time_stretch", fake)
    return calls


def test_session_bars():
    assert session_bars(128.0, 128.0) == 8
    assert session_bars(161.3, 128.0) == 8
    assert session_bars(86.0, 128.0) == 16
    assert session_bars(170.0, 86.0) == 4
    assert session_bars(128.0, 128.0, 16) == 16
    assert session_bars(86.0, 128.0, 16) == 32


def test_session_bars_switches_at_the_halfway_point():
    # A session tempo 2 ** 0.5 times the track's is half way between 8 bars and 16 bars on the log scale
    assert session_bars(128.0, 128.0 * 2**0.5 * (1 - 1e-9)) == 8
    assert session_bars(128.0, 128.0 * 2**0.5 * (1 + 1e-9)) == 16
    assert session_bars(1.0, 1.0, 1) == 1  # one bar has no half to offer


def test_session_bars_rejects_bad_input():
    with pytest.raises(StretchError, match="positive"):
        session_bars(0.0, 128.0)
    with pytest.raises(StretchError, match="positive"):
        session_bars(128.0, -1.0)
    with pytest.raises(StretchError, match="at least one bar"):
        session_bars(128.0, 128.0, 0)


def test_loop_path():
    assert loop_path(Path("/c"), 3, "drums", 82688, -2) == Path("/c/loop-3-drums-82688--2.wav")
    assert loop_path(Path("/c"), 3, "drums", 82688, 0, bars=16) == Path("/c/loop-3-16b-drums-82688-0.wav")


def test_overshoot_is_not_clipped(tmp_path, monkeypatch, flat_timing):
    n = 44100
    src = write(tmp_path / "src.wav", noise(n))

    def loud(x, sr, **kwargs):
        out = np.zeros((2, n), dtype=np.float32)
        out[:, 100] = 1.3
        out[:, 200] = -1.3
        return out

    monkeypatch.setattr(pedalboard, "time_stretch", loud)
    audio = read(stretch_loop(src, tmp_path / "out.wav", n, semitones=1))
    assert audio.max() == np.float32(1.3)
    assert audio.min() == np.float32(-1.3)


@pytest.mark.parametrize(
    "stem, expected",
    [("vocals", CALL_A), ("drums", CALL_A_NO_FORMANTS), ("bass", CALL_A_NO_FORMANTS), ("other", CALL_A_NO_FORMANTS), ("mix", CALL_A_NO_FORMANTS)],
)
def test_stretch_uses_call_a(tmp_path, exact_rubber_band, stem, expected):
    frames, n = 50000, 55000
    source = noise(frames)
    src = write(tmp_path / "src.wav", source)
    stretch_loop(src, tmp_path / "out.wav", n, semitones=-3, stem=stem)
    (probe,), (loop,) = exact_rubber_band.probes, exact_rubber_band.loops
    for call in (probe, loop):
        # the probe is timed with the very call it measures: call A for the vocals, call A without formants for the rest
        assert call.kwargs == {**expected, "stretch_factor": round(frames / n, 9), "pitch_shift_in_semitones": -3}
        assert call.sr == SR  # pedalboard is told the audio is 44.1 kHz
        assert call.x.dtype == np.float32 and call.x.shape[0] == 2
    head, tail = stretch._padding(frames)
    x, s = loop.x, source.T
    assert x.shape == (2, head + frames + tail)
    # the loop, with its own tail in front of it and its own head behind it
    assert np.array_equal(x[:, head : head + frames], s)
    assert np.array_equal(x[:, :head], s[:, -head:]) and np.array_equal(x[:, head + frames :], s[:, :tail])


@pytest.mark.parametrize("n_out", [54999, 55001, 54000, 56000])
def test_a_stretch_one_sample_off_is_trimmed_or_padded(tmp_path, monkeypatch, flat_timing, n_out):
    n = 55000
    src = write(tmp_path / "src.wav", noise(50000))
    monkeypatch.setattr(pedalboard, "time_stretch", lambda x, sr, **kw: np.full((2, n_out), 0.5, dtype=np.float32))
    audio = read(stretch_loop(src, tmp_path / "out.wav", n))
    assert audio.shape == (n, 2)
    kept = min(n, n_out)
    assert np.all(audio[:kept] == 0.5)
    assert np.all(audio[kept:] == 0)


def grid_errors(tmp_path: Path, track_bpm: float, slice_bars: int, session_bpm: float, into_bars: int, semitones: int, loud: bool = False):
    """Stretch `slice_bars` bars of a click on every beat at `track_bpm` to `into_bars` bars at `session_bpm`.

    Returns how far each click is from its beat, in samples (late is positive), and the audio written.
    """
    n = into_bars * bar_samples(session_bpm)
    audio = clicks(track_bpm, slice_bars)
    audio *= np.float32((0.95 if loud else 0.5) / np.abs(audio).max())  # loud: Rubber Band's output goes over full scale
    n_in = len(audio)
    src = write(tmp_path / "src.wav", audio)
    out = stretch_loop(src, tmp_path / "out.wav", n, semitones, stem="drums")
    info = sf.info(out)
    assert (info.frames, info.channels, info.samplerate, info.format, info.subtype) == (n, 2, SR, "WAV", "FLOAT")
    written = read(out)
    expected = [round(k * bar_samples(track_bpm) / 4 * n / n_in) for k in range(slice_bars * 4)]
    return [found - e for found, e in zip(onsets(written[:, 0], expected), expected)], written


@pytest.mark.parametrize(
    "track_bpm, slice_bars, into_bars, semitones, overshoots",
    [
        pytest.param(124.0, 8, 8, 0, True, id="124-128"),
        pytest.param(120.0, 8, 8, 0, False, id="120-128"),
        pytest.param(100.0, 8, 8, 0, False, id="100-128"),
        pytest.param(140.0, 8, 8, 0, False, id="140-128"),
        pytest.param(179.0, 8, 8, 0, False, id="179-128-slowest-ratio"),
        pytest.param(92.0, 8, 8, 0, False, id="92-128-fastest-ratio"),
        pytest.param(120.0, 16, 16, 0, False, id="120-128-16-bars"),
        pytest.param(60.952, 16, 32, 0, False, id="16-bars-to-32-bars-at-1.05"),
        pytest.param(124.0, 8, 8, 3, False, id="124-128-up-3-semitones"),
    ],
)
def test_clicks_land_on_the_grid(tmp_path, track_bpm, slice_bars, into_bars, semitones, overshoots):
    # Rubber Band alone is out by up to 1982 samples on the 16-bar row and 2050 on the 32-bar one; with the correction no click may be
    # more than 88 off, the first as well as the last. The first row also shows that the overshoot of Rubber Band's output is kept.
    errors, written = grid_errors(tmp_path, track_bpm, slice_bars, 128.0, into_bars, semitones, loud=overshoots)
    assert max(abs(e) for e in errors) <= 88, errors
    if overshoots:
        assert np.abs(written).max() > 1.0  # not clipped, not normalised


def small_clicks(tmp_path: Path, bars: int = 2) -> tuple[Path, int, list[int]]:
    """A short click loop on disk at 124 BPM, the frames it is wanted at for 128 BPM, and where its clicks should land."""
    n = bars * bar_samples(128.0)
    src = write(tmp_path / "src.wav", clicks(124.0, bars))
    return src, n, [round(k * bar_samples(128.0) / 4) for k in range(bars * 4)]


def test_the_start_shift_cuts_the_loop_out_in_the_right_place(tmp_path, exact_rubber_band, monkeypatch):
    src, n, expected = small_clicks(tmp_path)
    true = stretch._measure(round(2 * bar_samples(124.0) / n, 9), 0, CALL_A_NO_FORMANTS)  # where an exact Rubber Band puts the start
    where = {}
    for name, off in (("right", 0), ("start too late", 40), ("start too early", -40)):
        monkeypatch.setattr(stretch, "_timing", lambda ratio, semitones, call, off=off: Timing(true.slope, true.shift + off))
        audio = read(stretch_loop(src, tmp_path / f"{name}.wav", n, stem="drums"))
        where[name] = np.median(np.array(onsets(audio[:, 0], expected)) - expected)
    assert abs(where["right"]) <= 3
    # a start believed 40 frames later than it is cuts 40 frames too much off the front, so the loop comes out 40 early; and the reverse
    assert abs(where["start too late"] + 40) <= 3
    assert abs(where["start too early"] - 40) <= 3


def test_a_wrong_slope_is_felt_along_the_loop(tmp_path, exact_rubber_band, monkeypatch):
    src, n, expected = small_clicks(tmp_path)
    true = stretch._measure(round(2 * bar_samples(124.0) / n, 9), 0, CALL_A_NO_FORMANTS)
    monkeypatch.setattr(stretch, "_timing", lambda ratio, semitones, call: Timing(true.slope * 1.001, true.shift))  # 0.1 percent too steep
    audio = read(stretch_loop(src, tmp_path / "out.wav", n, stem="drums"))
    errors = np.array(onsets(audio[:, 0], expected)) - expected
    assert abs(errors[0]) <= 2 and 100 < abs(errors[-1]) < 200  # nothing at the start, 0.1 percent of the length at the end


@pytest.mark.parametrize("broken", ["raises", "silent", "wrong ratio"])
def test_a_bad_probe_falls_back_to_no_correction(tmp_path, caplog, exact_rubber_band, monkeypatch, broken):
    src, n, expected = small_clicks(tmp_path)
    exact = pedalboard.time_stretch

    def bad_probe(x, sr, **kwargs):
        if x.shape[1] <= stretch.PROBE_FRAMES:
            return exact(x, sr, **kwargs)
        if broken == "raises":
            raise RuntimeError("no memory\nfor the probe")
        if broken == "silent":
            return np.zeros_like(x)
        return exact(x, sr, **{**kwargs, "stretch_factor": kwargs["stretch_factor"] * 1.02})

    monkeypatch.setattr(pedalboard, "time_stretch", bad_probe)
    with caplog.at_level(logging.WARNING, logger="fableton.engine.stretch"):
        audio = read(stretch_loop(src, tmp_path / "out.wav", n, stem="drums"))
    assert len(audio) == n  # still exactly the length wanted
    assert [r.levelno for r in caplog.records] == [logging.WARNING]
    assert "without a correction" in caplog.text and "\n" not in caplog.records[0].getMessage()
    assert not any(slot.timing for slot in stretch._slots.values())  # nothing kept, so the next loop tries again
    assert max(abs(np.array(onsets(audio[:, 0], expected)) - expected)) <= 3  # an exact Rubber Band needs no correction anyway
    monkeypatch.setattr(pedalboard, "time_stretch", exact)  # the next loop at the same ratio measures properly
    stretch_loop(src, tmp_path / "again.wav", n, stem="drums")
    assert [bool(slot.timing) for slot in stretch._slots.values()] == [True]


def test_same_length_no_pitch_is_a_copy(tmp_path, monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("a copy must not call Rubber Band")

    monkeypatch.setattr(pedalboard, "time_stretch", never)  # the timing probe goes through Rubber Band too, so there is none either
    audio = noise(30000, seed=5)
    src = write(tmp_path / "src.wav", audio)
    out = stretch_loop(src, tmp_path / "sub" / "out.wav", len(audio))
    assert np.array_equal(read(out), audio)
    assert sf.info(out).subtype == "FLOAT"
    assert stretch._slots == {}


@pytest.mark.parametrize("extra", [-32, -3, 3, 32])
def test_a_source_near_the_wanted_length_is_cut_or_padded_not_stretched(tmp_path, monkeypatch, extra):
    def never(*args, **kwargs):
        raise AssertionError("a source within 32 frames must not go through Rubber Band")

    monkeypatch.setattr(pedalboard, "time_stretch", never)
    n = 661504  # a 128 BPM bar count; a 128 BPM slice is 661,500 frames
    audio = noise(n + extra, seed=6)
    out = read(stretch_loop(write(tmp_path / "src.wav", audio), tmp_path / "out.wav", n))
    assert len(out) == n
    kept = min(n, len(audio))
    assert np.array_equal(out[:kept], audio[:kept]) and not out[kept:].any()  # bit for bit, then silence if it was short
    assert stretch._slots == {}


def test_thirty_three_frames_out_is_stretched_and_a_shift_always_is(tmp_path, exact_rubber_band):
    n = 20000
    stretch_loop(write(tmp_path / "a.wav", noise(n + 33)), tmp_path / "a-out.wav", n)
    stretch_loop(write(tmp_path / "b.wav", noise(n)), tmp_path / "b-out.wav", n, semitones=2)
    assert len(exact_rubber_band.loops) == 2


def test_mono_source_is_duplicated_to_both_channels(tmp_path, monkeypatch):
    monkeypatch.setattr(pedalboard, "time_stretch", lambda *a, **k: pytest.fail("a copy must not call Rubber Band"))
    mono = noise(20000)[:, 0]
    src = write(tmp_path / "mono.wav", mono)
    audio = read(stretch_loop(src, tmp_path / "out.wav", len(mono)))
    assert audio.shape == (20000, 2)
    assert np.array_equal(audio[:, 0], mono) and np.array_equal(audio[:, 1], mono)


def test_mono_source_is_stretched_as_stereo(tmp_path, monkeypatch, flat_timing):
    seen = []

    def record(x, sr, **kwargs):
        seen.append(x.shape)
        return np.zeros((2, 30000), dtype=np.float32)

    monkeypatch.setattr(pedalboard, "time_stretch", record)
    src = write(tmp_path / "mono.wav", noise(20000)[:, 0])
    assert read(stretch_loop(src, tmp_path / "out.wav", 30000)).shape == (30000, 2)
    head, tail = stretch._padding(20000)
    assert seen == [(2, head + 20000 + tail)]


def _missing(folder: Path) -> Path:
    return folder / "gone.wav"


def _garbage(folder: Path) -> Path:
    path = folder / "junk.wav"
    path.write_bytes(b"this is not audio" * 200)
    return path


def _empty(folder: Path) -> Path:
    return write(folder / "empty.wav", np.zeros((0, 2), dtype=np.float32))


def _wrong_rate(folder: Path) -> Path:
    return write(folder / "48k.wav", np.zeros((48000, 2), dtype=np.float32), sr=48000)


def _six_channels(folder: Path) -> Path:
    return write(folder / "six.wav", np.zeros((1000, 6), dtype=np.float32))


@pytest.mark.parametrize("make", [_missing, _garbage, _empty, _wrong_rate, _six_channels])
def test_unreadable_source_raises_stretch_error(tmp_path, make):
    src = make(tmp_path)
    dst = tmp_path / "out.wav"
    with pytest.raises(StretchError) as err:
        stretch_loop(src, dst, 44100)
    assert src.name in str(err.value)
    assert "\n" not in str(err.value)
    assert not dst.exists()


def test_a_rubber_band_failure_raises_stretch_error(tmp_path, monkeypatch, flat_timing):
    def refuse(x, sr, **kwargs):
        raise RuntimeError("stretch ratio\nout of range")

    monkeypatch.setattr(pedalboard, "time_stretch", refuse)
    src = write(tmp_path / "src.wav", noise(1000))
    with pytest.raises(StretchError, match="src.wav: stretch ratio out of range$"):
        stretch_loop(src, tmp_path / "out.wav", 2000)
    assert not (tmp_path / "out.wav").exists()


@pytest.mark.parametrize("n_samples", [0, -5])
def test_non_positive_length_raises_stretch_error(tmp_path, n_samples):
    src = write(tmp_path / "src.wav", noise(1000))
    with pytest.raises(StretchError, match="positive"):
        stretch_loop(src, tmp_path / "out.wav", n_samples)


def test_a_loop_appears_whole_or_not_at_all(tmp_path, monkeypatch):
    src = write(tmp_path / "src.wav", noise(5000))
    dst = tmp_path / "cache" / "out.wav"
    dst.parent.mkdir()
    real_write = sf.write
    seen = []

    def spy(file, *args, **kwargs):
        seen.append((Path(file), dst.exists()))
        return real_write(file, *args, **kwargs)

    monkeypatch.setattr(sf, "write", spy)
    stretch_loop(src, dst, 5000)
    (written, dst_existed), = seen
    assert written != dst and written.parent == dst.parent and not dst_existed
    assert list(dst.parent.iterdir()) == [dst]


def test_a_failed_write_leaves_nothing_behind(tmp_path, monkeypatch):
    src = write(tmp_path / "src.wav", noise(5000))
    dst = tmp_path / "cache" / "out.wav"
    dst.parent.mkdir()
    real_write = sf.write

    def fail_after_starting(file, *args, **kwargs):
        real_write(file, *args, **kwargs)
        raise OSError("No space left on device")

    monkeypatch.setattr(sf, "write", fail_after_starting)
    with pytest.raises(StretchError, match="out.wav"):
        stretch_loop(src, dst, 5000)
    assert list(dst.parent.iterdir()) == []


def test_pitch_shift_moves_a_sine_and_keeps_its_level(tmp_path):
    tone = (0.5 * np.sin(2 * np.pi * 440 * np.arange(2 * SR) / SR)).astype(np.float32)
    src = write(tmp_path / "src.wav", np.column_stack([tone, tone]))
    audio = read(stretch_loop(src, tmp_path / "out.wav", len(tone), semitones=3, stem="bass"))
    window = audio[SR // 2 : SR // 2 + SR, 0]  # one second, so one FFT bin is one hertz
    spectrum = np.abs(np.fft.rfft(window * np.hanning(len(window))))
    assert abs(np.argmax(spectrum) * SR / len(window) - 440 * 2 ** (3 / 12)) < 2
    assert np.sqrt(np.mean(window**2)) > 0.9 * np.sqrt(np.mean(tone**2))  # without formant preservation a tone keeps its level (docs section 10)


def test_four_stems_share_one_timing_measurement(tmp_path, exact_rubber_band):
    cache = tmp_path / "cache"

    def deck(tag: str, semitones: int = 0, stems=("vocals", "drums", "bass", "other")) -> list:
        return [
            (write(tmp_path / f"{stem}.wav", noise(30000, seed=i)), cache / f"loop-{tag}-{stem}.wav", 33000, semitones, stem)
            for i, stem in enumerate(stems)
        ]

    stretch_many(deck("a"))  # four stems at once on four threads, one probe: with no shift the formants setting changes nothing
    assert (len(exact_rubber_band.probes), len(exact_rubber_band.loops)) == (1, 4)
    assert exact_rubber_band.probes[0].kwargs["stretch_factor"] == round(30000 / 33000, 9)
    stretch_many(deck("b"))  # the same ratio again: nothing new to measure
    assert (len(exact_rubber_band.probes), len(exact_rubber_band.loops)) == (1, 8)
    stretch_many(deck("c", semitones=2))  # a shift is a new timing, and the vocals (formants kept) are timed apart from the other three
    assert (len(exact_rubber_band.probes), len(exact_rubber_band.loops)) == (3, 12)
    stretch_many([(tmp_path / "vocals.wav", cache / "loop-d.wav", 36000, 0, "vocals")])  # so is a different ratio
    assert (len(exact_rubber_band.probes), len(exact_rubber_band.loops)) == (4, 13)


def test_a_long_loop_in_pieces_matches_the_same_loop_in_one(tmp_path, exact_rubber_band, monkeypatch):
    frames = 100000
    t = np.arange(frames)
    # smooth, so a piece placed half a frame out is no matter, and a whole number of cycles in the loop, so it has no seam where it wraps
    tone = sum(0.2 * np.sin(2 * np.pi * cycles * t / frames) for cycles in (180, 385, 703)).astype(np.float32)
    source = np.column_stack([tone, tone])
    n = round(frames / 1.05)
    src = write(tmp_path / "src.wav", source)
    whole = read(stretch_loop(src, tmp_path / "whole.wav", n, stem="drums"))
    assert len(exact_rubber_band.loops) == 1
    small_calls(monkeypatch, max_call=50000)
    assert stretch._piece_count(frames, n, 0) == 4
    pieces = read(stretch_loop(src, tmp_path / "pieces.wav", n, stem="drums"))
    assert len(exact_rubber_band.loops) == 1 + 4
    # with a Rubber Band that is exact the pieces are the same audio, so the crossfades add up to the loop and every join is where it belongs
    # (a piece a frame out would show as 0.016 here, a crossfade that does not add up to one as 0.1 or more)
    assert pieces.shape == whole.shape
    assert np.abs(pieces - whole).max() < 0.01


def small_calls(monkeypatch, max_call: int) -> None:
    """Let a call to Rubber Band hold only `max_call` frames, shifted or not, and a join move only 2000, so a short test loop has to be stretched in pieces."""
    monkeypatch.setattr(stretch, "MAX_CALL_FRAMES", max_call)
    monkeypatch.setattr(stretch, "MAX_SHIFTED_CALL_FRAMES", max_call)
    monkeypatch.setattr(stretch, "CUT_SEARCH", 2000)


def test_the_fade_out_and_the_fade_in_at_a_join_cover_the_same_frames(tmp_path, exact_rubber_band, monkeypatch):
    # a steady 0.5 stays 0.5 through every join only if the two gains add up to one on every frame, so no frame of fade is missing or doubled
    frames, n = 100000, round(100000 / 1.05)
    src = write(tmp_path / "src.wav", np.full((frames, 2), 0.5, dtype=np.float32))
    small_calls(monkeypatch, max_call=50000)
    assert stretch._piece_count(frames, n, 0) == 4
    out = read(stretch_loop(src, tmp_path / "out.wav", n, stem="drums"))
    assert np.abs(out - 0.5).max() < 1e-4  # about 1e-7 as built; one fade a frame out from the other makes it 4e-3


def test_a_join_is_a_ramp_from_one_piece_to_the_next_not_a_splice(tmp_path, monkeypatch, flat_timing):
    # The stand-in gives each piece its own steady level, so a join shows as the way from one level to the next. The tests around this
    # one pass with no fade at all, because their pieces are the same audio and agree where they meet; here a butt splice is one step of
    # the whole 0.2 between two frames, where the fade never moves more than 0.7 percent of it (1.4e-3) from one frame to the next.
    frames, n = 100000, round(100000 / 1.05)
    src = write(tmp_path / "src.wav", noise(frames))
    small_calls(monkeypatch, max_call=50000)
    levels = [0.2, 0.4, 0.6, 0.8]
    made = iter(levels)
    monkeypatch.setattr(
        pedalboard, "time_stretch", lambda x, sr, **kw: np.full((2, round(x.shape[1] / kw["stretch_factor"])), next(made), dtype=np.float32)
    )
    out = read(stretch_loop(src, tmp_path / "out.wav", n, stem="drums"))[:, 0].astype(np.float64)
    assert next(made, None) is None  # four pieces, so three joins
    assert out[0] == pytest.approx(0.2) and out[-1] == pytest.approx(0.8)
    steps = np.diff(out)
    assert steps.min() > -1e-6  # only ever on the way up to the next piece's level
    assert steps.max() < 0.02 * 0.2, steps.max()  # no splice, and no fade of under 79 frames (1.8 ms) either
    for low, high in zip(levels, levels[1:]):
        between = np.flatnonzero((out > low + 1e-6) & (out < high - 1e-6))
        # one unbroken ramp between the two levels, as long as the fade
        assert len(between) == stretch.JOIN_FRAMES and between[-1] - between[0] + 1 == len(between)


@pytest.mark.parametrize(
    "frames, semitones, pieces",
    [
        # no shift: one call holds a loop of up to 2,031,937 frames
        (1_000_000, 0, 1), (1_003_922, 0, 1), (2_031_937, 0, 1), (2_031_938, 0, 2), (2_778_320, 0, 2), (3_700_000, 0, 2), (5_000_000, 0, 3),
        (9_000_000, 0, 5),
        # any shift, up or down: one call holds a loop of up to 1,003,921 frames
        (700_000, -7, 1), (1_003_921, -7, 1), (1_003_922, -7, 2), (1_003_921, 1, 1), (1_003_922, 1, 2), (1_919_170, -1, 2), (1_919_171, -1, 3),
        (2_031_937, 3, 3), (5_000_000, 12, 6),
    ],
)
def test_a_loop_is_cut_into_the_fewest_pieces_that_keep_every_call_under_the_bend(frames, semitones, pieces):
    n = round(frames / 1.05)
    assert stretch._piece_count(frames, n, semitones) == pieces
    # each limit sits 8192 frames under the first step a call could meet: 2**21 frames in with no shift, 2**20 with one
    assert stretch.MAX_CALL_FRAMES == 2**21 - 8192 and stretch.BEND_FRAMES == 2**21
    assert stretch.MAX_SHIFTED_CALL_FRAMES == 2**20 - 8192 and stretch.SHIFTED_BEND_FRAMES == 2**20
    limit = stretch.MAX_SHIFTED_CALL_FRAMES if semitones else stretch.MAX_CALL_FRAMES
    # the longest call a piece can need: its share of the loop, as far as a join may move, and as far as it goes on past it, at both ends
    reach = 2 * (stretch.CUT_SEARCH + stretch._half_join(frames, n))
    longest = stretch._call_frames(math.ceil(frames / pieces) + reach) if pieces > 1 else stretch._call_frames(frames)
    assert longest <= limit
    if pieces > 1:  # and one fewer would not fit
        fewer = stretch._call_frames(frames) if pieces == 2 else stretch._call_frames(math.ceil(frames / (pieces - 1)) + reach)
        assert fewer > limit


@pytest.mark.parametrize(
    "bars, bpm, semitones, pieces",
    [
        # 16 bars: one call down to about 83 BPM with no shift, and only down to about 169 BPM with one
        (16, 130.0, 0, 1), (16, 100.0, 0, 1), (16, 84.0, 0, 1), (16, 82.0, 0, 2), (16, 60.0, 0, 2),
        (16, 169.0, -7, 1), (16, 168.0, -7, 2), (16, 130.0, -7, 2), (16, 100.0, -7, 2), (16, 89.0, 3, 2), (16, 88.0, 3, 3), (16, 60.0, 3, 3),
        # 8 bars: one call at any tempo a track has with no shift, and down to about 84 BPM with one
        (8, 128.0, 0, 1), (8, 60.0, 0, 1), (8, 128.0, -7, 1), (8, 85.0, -7, 1), (8, 84.0, -7, 2), (8, 84.0, 3, 2),
    ],
)
def test_which_slices_are_cut_by_tempo_and_shift(bars, bpm, semitones, pieces):
    frames = round(bars * 4 * 60 / bpm * SR)
    assert stretch._piece_count(frames, round(frames / 1.05), semitones) == pieces


@pytest.mark.parametrize(
    "frames, semitones, calls",
    [(1_003_921, -7, 1), (1_003_922, -7, 2), (1_003_921, 2, 1), (1_003_922, 2, 2), (1_003_922, 0, 1), (2_031_937, 0, 1), (2_031_938, 0, 2)],
)
def test_a_pitch_shift_lowers_how_much_one_call_to_rubber_band_is_given(tmp_path, monkeypatch, flat_timing, frames, semitones, calls):
    # Through `stretch_loop`, so the shift has to reach the piece count: either side of each limit with the real constants, and every
    # call's input (head pad, piece, tail pad) within the limit for its shift. Silence in and out: only the calls are looked at.
    sizes = []

    def silent(x, sr, **kwargs):
        sizes.append(x.shape[1])
        return np.zeros((2, round(x.shape[1] / kwargs["stretch_factor"])), dtype=np.float32)

    monkeypatch.setattr(pedalboard, "time_stretch", silent)
    src = write(tmp_path / "src.wav", np.zeros((frames, 2), dtype=np.float32))
    stretch_loop(src, tmp_path / "out.wav", round(frames / 1.05), semitones, stem="drums")
    assert len(sizes) == calls
    assert max(sizes) <= (2**20 if semitones else 2**21) - 8192


def test_a_shifted_long_loop_is_cut_before_rubber_bands_earlier_step(tmp_path):
    # Real Rubber Band. A 16-bar slice at 100 BPM is 1,693,440 frames: one call with no shift. With a shift the timing can step sooner
    # than 2**21 frames into a call; at this ratio and shift (1.28 at -7 semitones) it does about 1.57 M frames in (docs/measurements.md
    # section 9), and in one call the worst click is 447 samples out. In the two pieces a shifted loop this long is cut into it is 129.
    # Nothing is promised with a shift (the 129 is the stretcher's own wander at -7), so the bound only tells the two apart, with over
    # 100 samples each side.
    errors, _ = grid_errors(tmp_path, 100.0, 16, 128.0, 16, -7)
    assert max(abs(e) for e in errors) <= 250, errors


def sustained(frames: int, seed: int = 4, top_hz: int = 4000) -> np.ndarray:
    """Steady stereo noise, flat to `top_hz`, exactly periodic over `frames` (random phases, so no seam where the loop wraps), peak 0.5."""
    rng = np.random.default_rng(seed)
    top = int(top_hz * frames / SR)
    channels = []
    for _ in range(2):
        spectrum = np.zeros(frames // 2 + 1, dtype=complex)
        spectrum[20:top] = np.exp(1j * rng.uniform(0, 2 * np.pi, top - 20))
        x = np.fft.irfft(spectrum, frames)
        channels.append(x / np.abs(x).max() * 0.5)
    return np.stack(channels, axis=1).astype(np.float32)


def test_sustained_audio_keeps_its_level_through_a_join(tmp_path, monkeypatch):
    # Two stretches of the same sustained sound do not agree in phase, so a join between them can dip (docs/measurements.md section 9).
    # Measured on 80 joins in real stems, the 5 ms fade costs a 40 ms window 0.5 dB at the median; the 93 ms fade this replaced cost 2.6 dB
    # at the median, and 3.18 dB here (the 5 ms fade reads 0.13 dB). Windows within 3000 frames of the join must stay within 1.5 dB of
    # the same loop stretched in one piece.
    frames = 400000
    n = round(frames / 1.05)
    src = write(tmp_path / "src.wav", sustained(frames))
    whole = read(stretch_loop(src, tmp_path / "whole.wav", n, stem="drums"))
    small_calls(monkeypatch, max_call=300000)
    assert stretch._piece_count(frames, n, 0) == 2
    pieces = read(stretch_loop(src, tmp_path / "pieces.wav", n, stem="drums"))
    join = round(stretch._quietest(sustained(frames), frames // 2, stretch.CUT_SEARCH, max(round(stretch.JOIN_FRAMES * frames / n), 2)) * n / frames)
    near = range(join - 3000, join + 3000 - 1764, 441)
    level = lambda x, s: np.sqrt(np.mean(x[s : s + 1764, 0].astype(np.float64) ** 2))  # a 40 ms window
    deviation = [20 * np.log10(level(pieces, s) / level(whole, s)) for s in near]
    assert max(abs(d) for d in deviation) < 1.5, deviation


def test_the_quietest_spot_for_a_join():
    audio = noise(20000, seed=9)
    audio[12000:13000] *= 0.001  # a gap
    assert 12000 + 200 <= stretch._quietest(audio, 11000, 3000, 400) <= 13000 - 200
    assert stretch._quietest(audio, 11000, 100, 400) in range(10900, 11100)  # never outside the radius
    assert stretch._quietest(audio, 10, 3000, 400) >= 400  # nor off either end of the audio


def job(folder: Path, name: str, src_mtime: float = 1000.0, dst_mtime: float | None = None) -> tuple:
    src = folder / f"{name}-src.wav"
    src.write_bytes(b"x")
    os.utime(src, (src_mtime, src_mtime))
    dst = folder / f"loop-{name}.wav"
    if dst_mtime is not None:
        dst.write_bytes(b"y")
        os.utime(dst, (dst_mtime, dst_mtime))
    return (src, dst, 1000, 0, "drums")


def test_stretch_many_skips_fresh_files(tmp_path, monkeypatch):
    jobs = [
        job(tmp_path, "fresh", src_mtime=1000, dst_mtime=2000),
        job(tmp_path, "stale", src_mtime=1000, dst_mtime=500),
        job(tmp_path, "same", src_mtime=1000, dst_mtime=1000),
        job(tmp_path, "new"),
    ]
    ran = []

    def fake(src, dst, n_samples, semitones, stem):
        ran.append((src, dst, n_samples, semitones, stem))
        dst.write_bytes(b"z")
        return dst

    monkeypatch.setattr("fableton.engine.stretch.stretch_loop", fake)
    result = stretch_many(jobs)
    assert result == [j[1] for j in jobs]
    assert sorted(ran) == sorted(jobs[1:])
    assert (tmp_path / "loop-fresh.wav").read_bytes() == b"y"


def test_stretch_many_with_no_jobs(tmp_path):
    assert stretch_many([]) == []


def test_stretch_many_runs_four_at_once(tmp_path, monkeypatch):
    barrier = threading.Barrier(4, timeout=10)  # passes only if four jobs are running together

    def fake(src, dst, n_samples, semitones, stem):
        barrier.wait()
        return dst

    monkeypatch.setattr("fableton.engine.stretch.stretch_loop", fake)
    jobs = [job(tmp_path, f"j{i}") for i in range(4)]
    assert stretch_many(jobs) == [j[1] for j in jobs]


def test_the_small_resample_is_never_entered_by_two_threads_at_once(tmp_path, monkeypatch):
    # soxr segfaults the whole process when two threads call it together (a deck reload killed the app), so the four stems of a deck,
    # which Rubber Band stretches side by side, must take the small resample that puts a stretch on the grid one at a time.
    inside, most, entered, guard = [0], [0], [0], threading.Lock()
    arrive = threading.Barrier(WORKERS, timeout=10)  # all four stems reach the resample together, so an overlap cannot be missed

    def rubber_band(x, sr, **kwargs):
        arrive.wait()
        return np.zeros((2, round(x.shape[1] / kwargs["stretch_factor"])), dtype=np.float32)

    def resample(x, sr_in, sr_out, quality):
        with guard:
            inside[0] += 1
            entered[0] += 1
            most[0] = max(most[0], inside[0])
        time.sleep(0.02)  # long enough for the other three to come in if they may
        with guard:
            inside[0] -= 1
        return x

    monkeypatch.setattr(pedalboard, "time_stretch", rubber_band)
    monkeypatch.setattr(stretch, "soxr", SimpleNamespace(resample=resample))
    monkeypatch.setattr(stretch, "_timing", lambda ratio, semitones, call: Timing(1.002 / ratio, 0.0))  # a grid that is not 1: the resample runs
    jobs = [(write(tmp_path / f"{stem}.wav", noise(30000, seed=i)), tmp_path / f"loop-{stem}.wav", 33000, 0, stem) for i, stem in enumerate(STEMS)]
    stretch_many(jobs)
    assert entered[0] >= WORKERS  # the stand-in was reached by every stem
    assert most[0] == 1, f"{most[0]} threads were inside soxr at once"


def test_stretch_many_raises_the_first_failure_in_job_order_after_the_rest_finish(tmp_path, monkeypatch):
    jobs = [job(tmp_path, f"j{i}") for i in range(6)]
    three_failed = threading.Event()
    finished = []

    def fake(src, dst, n_samples, semitones, stem):
        if dst == jobs[3][1]:
            three_failed.set()  # job 3 fails first in time...
            raise StretchError("bad 3")
        if dst == jobs[1][1]:
            three_failed.wait(timeout=10)
            raise StretchError("bad 1")  # ...but job 1 is first in job order
        finished.append(dst)
        return dst

    monkeypatch.setattr("fableton.engine.stretch.stretch_loop", fake)
    with pytest.raises(StretchError, match="bad 1"):
        stretch_many(jobs)
    assert sorted(finished) == sorted(j[1] for j in (jobs[0], jobs[2], jobs[4], jobs[5]))


def test_prune_removes_only_unkept_loop_files(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    kept = a / "loop-0-drums-82688-0.wav"
    doomed = [a / "loop-1-drums-82688-0.wav", b / "loop-2-16b-vocals-82688--2.wav", b / "loop-0-drums-82688-0.wav"]
    survivors = [
        kept,
        a / "phrase-0-drums.wav",
        a / "drums.wav",
        a / "loop-notes.txt",
        a / "loop-1-drums-82688-0.wav.tmp",
        a / "sub" / "loop-9-bass-82688-0.wav",
    ]
    (a / "sub").mkdir()
    for path in doomed + survivors:
        path.write_bytes(b"x")
    assert prune_loops([a, b, tmp_path / "not-there"], {kept}) == 3
    assert [p for p in doomed if p.exists()] == []
    assert all(p.exists() for p in survivors)


def test_prune_with_nothing_to_remove(tmp_path):
    kept = tmp_path / "loop-0-drums-82688-0.wav"
    kept.write_bytes(b"x")
    assert prune_loops(iter([tmp_path]), {kept}) == 0
    assert kept.exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="chmod denies nothing to root")
def test_prune_skips_a_folder_or_file_it_cannot_look_at_and_warns_once_for_each_folder(tmp_path, caplog):
    shut = tmp_path / "shut"  # its parent cannot be searched: the folder itself cannot be looked at
    (shut / "cache").mkdir(parents=True)
    listed = tmp_path / "listed"  # its names can be read, its files cannot be looked at
    listed.mkdir()
    (listed / "loop-0-a-1-0.wav").write_bytes(b"x")
    (listed / "loop-0-b-1-0.wav").write_bytes(b"x")
    fine = tmp_path / "fine"
    fine.mkdir()
    (fine / "loop-0-a-1-0.wav").write_bytes(b"x")
    shut.chmod(0)
    listed.chmod(0o444)
    try:
        assert prune_loops([shut / "cache", listed, fine], set()) == 1  # does not raise; the readable folder is still pruned
    finally:
        shut.chmod(0o755)
        listed.chmod(0o755)
    assert not (fine / "loop-0-a-1-0.wav").exists() and (listed / "loop-0-a-1-0.wav").exists()
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 2  # one for each folder, not for each file
