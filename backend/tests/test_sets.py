"""The set compiler and the dry runner."""

from __future__ import annotations

import textwrap
import threading
from pathlib import Path

import pytest

from fableton.sets import perform
from fableton.sets.perform import Api, Clock, run
from fableton.sets.plan import compile_plan, entry, load_plan, mask_of, seconds


def write_plan(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "plan.py"
    p.write_text(textwrap.dedent(body))
    return p


TOY = """
    TEMPO0 = 140
    BPM = {7: 140.0, 5: 130.0, 1: 140.0}
    LOAD_SECONDS = 2.0
    APPEARANCES = [
        dict(name="bed", deck=0, track=7, start=0, phrases=[1, 2, (3, 16), 4], stems="-DBO", thin=True),
        dict(name="vox", deck=4, track=5, start=1, phrases=[3, 4, 5, 6], stems="V---", vol=0.8, pitch=-1),
        dict(name="next", deck=1, track=1, start=5, phrases=[4, 5], events=[(1, 0, "stems", "VDBO"), (1, 8, "vol", 0.85)]),
    ]
    EVENTS = [(4, 16, "tempo", 144), (4, 24, "tempo", 148)]
"""


def test_entries_accept_bar_counts():
    assert entry(3) == (3, 8)
    assert entry((3, 16)) == (3, 16)
    with pytest.raises(ValueError):
        entry((3, 12))


def test_mask():
    assert mask_of("V-B-") == [False, True, False, True]


def test_compile_sixteen_bar_section_spans_two_windows(tmp_path):
    plan = load_plan(write_plan(tmp_path, TOY))
    c = compile_plan(plan)
    assert c["last"] == 7  # bed: 1 + 1 + 2 + 1 = 5 windows, next ends at 7
    fires = {(w, a[4]) for w, acts in c["launches"].items() for a in acts if a[0] == "fire" and a[1] == 0}
    assert fires == {(0, 1), (1, 2), (2, 3), (4, 4)}  # phrase 3 is launched once and plays 16 bars
    loads = [ld for v in c["loads"].values() for ld in v]
    sixteen = [ld for ld in loads if ld["bars"] == 16]
    assert len(sixteen) == 1 and sixteen[0]["phrase"] == 3 and sixteen[0]["window"] <= 0
    assert all(ld["pitch"] == -1 for ld in loads if ld["deck"] == 4)
    assert ("stop", 0, 3, "bed") in c["launches"][5]
    assert abs(seconds(plan) - (5 * 32 * 60 / 140 + 2 * 32 * 60 / 148)) < 1.0


def test_deck_reused_back_to_back_gets_its_stems_after_the_thin(tmp_path):
    body = TOY.replace('deck=1, track=1, start=5', 'deck=0, track=1, start=5')
    plan = load_plan(write_plan(tmp_path, body))
    c = compile_plan(plan)
    moves = sorted(c["timed"][4], key=lambda x: x[0])
    thin = [b for b, act in moves if act[0] == "stem" and act[3] is True]
    opens = [b for b, act in moves if act[0] == "stem" and act[1] == 0 and act[3] is False]
    assert thin and opens and max(thin) < min(opens)  # the next appearance's stems come after the thin-out


def test_raw_sample_occupies_its_windows_and_fires_once(tmp_path):
    body = TOY + """
    APPEARANCES.append(dict(name="typing", deck=7, file="/tmp/typing.wav", start=2, windows=3, stems="V---", vol=0.8))
    """
    plan = load_plan(write_plan(tmp_path, body))
    c = compile_plan(plan)
    fires = [a for w, acts in c["launches"].items() for a in acts if a[0] == "fire" and a[1] == 7]
    assert len(fires) == 1 and fires[0][3] == "typing"
    assert ("stop", 7, 0, "typing") in c["launches"][5]
    ld = [ld for v in c["loads"].values() for ld in v if "file" in ld]
    assert len(ld) == 1 and ld[0]["need"] == 2
    api = Api("http://127.0.0.1:1", "", dry=True, speed=400.0)
    assert run(plan, api, Clock(None, dry=True, speed=400.0, tempo=plan.TEMPO0)) == 0


def test_macro_events_compile_to_bus_moves(tmp_path):
    body = TOY.replace('events=[(1, 0, "stems", "VDBO"), (1, 8, "vol", 0.85)]', 'events=[(1, 0, "macro", ("Filter Freq", 40)), (1, 16, "macro", ("Filter Freq", 127))]')
    plan = load_plan(write_plan(tmp_path, body))
    c = compile_plan(plan)
    moves = [act for b, act in c["timed"][6] if act[0] == "macro"]
    assert moves == [("macro", 1, "Filter Freq", 40.0), ("macro", 1, "Filter Freq", 127.0)]


def test_double_booked_deck_is_refused(tmp_path):
    plan = load_plan(write_plan(tmp_path, TOY.replace('deck=1, track=1, start=5', 'deck=0, track=1, start=4')))
    with pytest.raises(ValueError, match="still busy"):
        compile_plan(plan)


def test_dry_run_plays_every_launch(tmp_path, capsys):
    plan = load_plan(write_plan(tmp_path, TOY))
    api = Api("http://127.0.0.1:1", "", dry=True, speed=400.0)
    clock = Clock(None, dry=True, speed=400.0, tempo=plan.TEMPO0)
    assert run(plan, api, clock) == 0
    out = capsys.readouterr().out
    assert out.count("FIRE") == 4 + 4 + 2
    assert "skip (not loaded)" not in out and "FAIL" not in out
    assert "Set finished" in out


def _fail(*args, **kwargs):
    raise AssertionError("nothing may be sent")


def test_set_play_refuses_the_engine_backend(tmp_path, monkeypatch, capsys):
    plan = load_plan(write_plan(tmp_path, TOY))
    (tmp_path / "token").write_text("secret")
    monkeypatch.setattr(perform, "read_health", lambda port, token: {"ok": True, "backend": "engine"})
    monkeypatch.setattr(perform.Api, "call", _fail)
    monkeypatch.setattr("fableton.live.client.LiveClient", _fail)
    monkeypatch.setattr("urllib.request.urlopen", _fail)
    assert perform.play(plan, tmp_path, 8765) == 2
    captured = capsys.readouterr()
    assert "Scripted sets play through Ableton Live. Start the app with FABLETON_BACKEND=live." in captured.err + captured.out


@pytest.fixture
def clocks(monkeypatch):
    """In place of `perform.Clock`, which follows the app's websocket on a thread of its own and dials it again every second for
    as long as the process lives: nothing is started and nothing is dialled. Returns what each clock would have been made with."""
    made: list[tuple] = []
    monkeypatch.setattr(perform, "Clock", lambda *args: made.append(args) or object())
    return made


def test_set_play_goes_ahead_on_the_live_backend(tmp_path, monkeypatch, clocks):
    plan = load_plan(write_plan(tmp_path, TOY))
    (tmp_path / "token").write_text("secret")
    monkeypatch.setattr(perform, "read_health", lambda port, token: {"ok": True, "backend": "live"})
    made = []
    monkeypatch.setattr("fableton.live.client.LiveClient", lambda host, port: made.append((host, port)) or object())
    monkeypatch.setattr(perform, "run", lambda plan, api, clock: 0)
    before = set(threading.enumerate())
    assert perform.play(plan, tmp_path, 8765) == 0
    assert len(made) == 1
    assert clocks == [("ws://127.0.0.1:8765/ws?t=secret", False, 30.0, 140)]  # the clock it would have followed: the app's own port
    assert [thread for thread in threading.enumerate() if thread not in before] == []  # no thread is left behind, dialling the app


def test_set_play_with_the_app_not_running_keeps_going(tmp_path, monkeypatch, clocks):
    plan = load_plan(write_plan(tmp_path, TOY))
    (tmp_path / "token").write_text("secret")
    monkeypatch.setattr(perform, "read_health", lambda port, token: None)
    monkeypatch.setattr("fableton.live.client.LiveClient", lambda host, port: object())
    monkeypatch.setattr(perform, "run", lambda plan, api, clock: 0)
    before = set(threading.enumerate())
    assert perform.play(plan, tmp_path, 8765) == 0
    assert len(clocks) == 1
    assert [thread for thread in threading.enumerate() if thread not in before] == []  # no thread is left behind, dialling the app


def test_set_play_dry_ignores_the_backend(tmp_path, monkeypatch):
    plan = load_plan(write_plan(tmp_path, TOY))
    monkeypatch.setattr(perform, "read_health", _fail)
    monkeypatch.setattr(perform, "run", lambda plan, api, clock: 0)
    assert perform.play(plan, tmp_path, 8765, dry=True, speed=400.0) == 0
