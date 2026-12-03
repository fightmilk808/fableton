import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from fableton.library.slices import SliceError, phrase_slice, slice_path, whole_file

SR = 44100


def write(path: Path, seconds: float, channels: int = 2, value: float = 0.25) -> Path:
    n = int(seconds * SR)
    data = np.full((n, channels), value, dtype=np.float32)
    data[:, 0] = np.linspace(0, 1, n)  # a ramp so we can check where the cut landed
    sf.write(path, data, SR, subtype="PCM_16")
    return path


def test_slice_is_exactly_eight_bars_of_samples(tmp_path):
    src = write(tmp_path / "s.wav", 60)
    out = phrase_slice(src, tmp_path / "out.wav", start_s=2.0, bpm=124.0, bars=8)
    data, sr = sf.read(out, always_2d=True)
    assert sr == SR
    assert len(data) == round(8 * 4 * 60 / 124 * SR)
    assert data.shape[1] == 2
    assert abs(data[0, 0] - 2.0 / 60) < 0.001  # starts at 2.0 s


def test_slice_pads_silence_past_the_end(tmp_path):
    src = write(tmp_path / "s.wav", 10)
    out = phrase_slice(src, tmp_path / "out.wav", start_s=5.0, bpm=120.0, bars=8)  # 16 s needed
    data, _ = sf.read(out, always_2d=True)
    assert len(data) == 16 * SR
    assert np.all(data[-SR:] == 0)


def test_slice_mono_source_becomes_stereo(tmp_path):
    src = write(tmp_path / "m.wav", 20, channels=1)
    out = phrase_slice(src, tmp_path / "out.wav", start_s=0.0, bpm=128.0, bars=4)
    data, _ = sf.read(out, always_2d=True)
    assert data.shape[1] == 2 and len(data) == round(4 * 4 * 60 / 128 * SR)


def test_slice_rejects_non_power_of_two_bars(tmp_path):
    src = write(tmp_path / "s.wav", 20)
    with pytest.raises(SliceError, match="power of two"):
        phrase_slice(src, tmp_path / "out.wav", start_s=0.0, bpm=128.0, bars=7)


def test_slice_rejects_bad_tempo_and_missing_file(tmp_path):
    src = write(tmp_path / "s.wav", 20)
    with pytest.raises(SliceError):
        phrase_slice(src, tmp_path / "out.wav", start_s=0.0, bpm=0.0, bars=8)
    with pytest.raises(SliceError, match="gone.wav"):
        phrase_slice(tmp_path / "gone.wav", tmp_path / "out.wav", start_s=0.0, bpm=128.0, bars=8)


def test_slice_resamples_to_44100(tmp_path):
    n = 48000 * 20
    sf.write(tmp_path / "hi.wav", np.zeros((n, 2), dtype=np.float32), 48000, subtype="PCM_16")
    out = phrase_slice(tmp_path / "hi.wav", tmp_path / "out.wav", start_s=0.0, bpm=120.0, bars=8)
    data, sr = sf.read(out, always_2d=True)
    assert sr == SR and len(data) == 16 * SR


def test_slice_path_names_phrase_and_stem():
    assert slice_path(Path("/data/stems/h1"), 2, "vocals") == Path("/data/stems/h1/phrase-2-vocals.wav")
    assert slice_path(Path("/data/stems/h1"), 0, "mix") == Path("/data/stems/h1/phrase-0-mix.wav")


def test_whole_file_decodes_mp3_to_wav(tmp_path):
    n = 2 * 48000
    tone = (0.4 * np.sin(2 * np.pi * 440 * np.arange(n) / 48000)).astype(np.float32)
    sf.write(tmp_path / "t.wav", tone, 48000, subtype="PCM_16")  # mono at 48 kHz, so decoding has to remix and resample
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp_path / "t.wav"), str(tmp_path / "t.mp3")], check=True)
    out = whole_file(tmp_path / "t.mp3", tmp_path / "sub" / "t.wav")
    info = sf.info(out)
    assert out == tmp_path / "sub" / "t.wav"
    assert (info.samplerate, info.channels, info.subtype, info.format) == (SR, 2, "PCM_16", "WAV")
    assert abs(info.duration - n / 48000) < 0.05


def test_whole_file_missing_source(tmp_path):
    with pytest.raises(SliceError, match="gone.mp3"):
        whole_file(tmp_path / "gone.mp3", tmp_path / "out.wav")
