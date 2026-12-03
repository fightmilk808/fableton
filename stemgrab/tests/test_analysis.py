import math
import struct
import wave

import pytest

from stemgrab import analysis

pytest.importorskip("librosa")


@pytest.mark.parametrize(("tonic", "minor", "expected"), [(0, False, "C"), (9, True, "Am"), (6, True, "F#m"), (3, False, "Eb")])
def test_key_from_a_profile_shaped_chroma(tonic, minor, expected):
    profile = analysis.MINOR_PROFILE if minor else analysis.MAJOR_PROFILE
    chroma = [profile[(i - tonic) % 12] for i in range(12)]
    assert analysis.key_from_chroma(chroma) == expected


def test_silent_chroma_has_no_key():
    assert analysis.key_from_chroma([0.0] * 12) == ""


def click_track(path, bpm=120, seconds=12, rate=22050):
    frames = bytearray()
    period = int(rate * 60 / bpm)
    for i in range(seconds * rate):
        n = i % period
        sample = int(20000 * math.exp(-n / 200) * math.sin(2 * math.pi * 1000 * n / rate)) if n < 2000 else 0
        frames += struct.pack("<h", sample)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(frames))
    return path


def test_bpm_of_a_click_track(tmp_path):
    assert analysis.estimate_bpm(click_track(tmp_path / "drums.wav")) == 120


def test_bpm_ignores_frame_jitter_a_missing_beat_and_a_stray_one():
    beats = [i * 0.5 + (0.011 if i % 2 else -0.011) for i in range(40) if i != 17]
    beats.insert(5, beats[4] + 0.12)
    assert analysis.bpm_from_beats(beats, 117.45) == 120


def test_bpm_falls_back_to_librosas_estimate_with_few_beats():
    assert analysis.bpm_from_beats([0.0, 0.5, 1.0], 117.4) == 117
    assert analysis.bpm_from_beats([], 0.0) is None


def test_a_failed_estimate_leaves_the_tags_out(tmp_path, capsys):
    missing = tmp_path / "missing.wav"
    assert analysis.estimate({"Drums": missing, "Bass": missing, "Other": missing}) == (None, "")
    assert "BPM and key skipped" in capsys.readouterr().err
