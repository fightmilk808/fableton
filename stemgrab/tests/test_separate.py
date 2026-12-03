import subprocess
import sys
from types import SimpleNamespace

import pytest

from conftest import FakeRunner, make_wav
from stemgrab import separate


def fake_torch(cuda: bool, mps: bool | None):
    backends = SimpleNamespace() if mps is None else SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps))
    return SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: cuda), backends=backends)


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [
        (False, True, "mps"),
        (True, False, "cuda"),
        (False, False, "cpu"),
        (False, None, "cpu"),  # a torch build without the mps backend
    ],
)
def test_pick_device(cuda, mps, expected):
    assert separate.pick_device(fake_torch(cuda, mps)) == expected


@pytest.mark.parametrize("device", ["mps", "cuda", "cpu"])
def test_command_uses_the_chosen_device(tmp_path, device):
    cmd = separate.build_command(tmp_path / "song.opus", tmp_path / "out", device)
    assert cmd[:3] == [sys.executable, "-m", "demucs"]
    assert cmd[cmd.index("-d") + 1] == device
    assert cmd[cmd.index("-n") + 1] == "htdemucs_ft"
    assert cmd[-1] == str(tmp_path / "song.opus")


def test_separate_returns_stems_in_order(tmp_path):
    runner = FakeRunner()
    stems = separate.separate(tmp_path / "song.flac", tmp_path / "demucs", "cpu", runner)
    assert list(stems) == ["Vocals", "Drums", "Bass", "Other"]
    assert all(p.exists() for p in stems.values())
    assert runner.kinds() == ["demucs"]


def test_separate_reports_a_missing_stem(tmp_path):
    def no_bass(cmd, **kwargs):
        out = tmp_path / "demucs" / "htdemucs_ft"
        for stem in ("vocals", "drums", "other"):
            make_wav(out / f"{stem}.wav")
        return subprocess.CompletedProcess(cmd, 0)

    with pytest.raises(separate.SeparateError, match="Bass"):
        separate.separate(tmp_path / "song.flac", tmp_path / "demucs", "cpu", no_bass)


def test_separate_reports_a_demucs_failure(tmp_path):
    def crash(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1)

    with pytest.raises(separate.SeparateError, match="code 1"):
        separate.separate(tmp_path / "song.flac", tmp_path / "demucs", "cpu", crash)
