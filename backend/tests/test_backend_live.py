"""The routes call a backend object; Live is the first backend behind it."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

import fableton
from fableton.backend import DeckLoadError
from fableton.config import load_settings
from fableton.library import deckfiles
from tests.apiharness import Harness


@pytest.fixture
def h(tmp_path):
    harness = Harness(tmp_path)
    yield harness
    harness.close()


def test_state_message_has_every_live_field_plus_backend(h):
    with h.client.websocket_connect("/ws") as ws:
        first = ws.receive_json()
    assert first["type"] == "live"
    state = first["state"]
    for key in ("connected", "template_ok", "reason", "tempo", "is_playing", "song_time", "quantize", "recording", "decks"):
        assert key in state
    assert state["connected"] is True and state["template_ok"] is True and state["reason"] is None
    assert state["tempo"] == 128.0 and state["quantize"] == 4
    assert len(state["decks"]) == 8
    for deck in state["decks"]:
        assert set(deck) == {"volume", "muted", "soloed", "stems_muted", "meter", "playing_scenes", "fired_scenes"}
    assert state["backend"] == "live"


def test_health_reports_the_backend(h):
    assert h.client.get("/api/health").json() == {"ok": True, "backend": "live"}


def test_unknown_backend_is_rejected(monkeypatch):
    monkeypatch.setenv("FABLETON_BACKEND", "tape")
    with pytest.raises(ValueError, match="FABLETON_BACKEND must be 'engine' or 'live'"):
        load_settings()
    for accepted in ("engine", "live"):
        monkeypatch.setenv("FABLETON_BACKEND", accepted)
        assert load_settings().backend == accepted


def test_routes_and_websocket_do_not_import_live():
    root = Path(fableton.__file__).parent
    needles = ("fableton" + ".live", "from fableton import " + "live")
    for name in ("api/control.py", "api/decks.py", "api/library.py", "ws.py", "backend.py"):
        text = (root / name).read_text()
        for needle in needles:
            assert needle not in text, f"{name} imports {needle}"


def test_deck_load_error_is_the_one_class_both_backends_raise():
    assert DeckLoadError is deckfiles.DeckLoadError


def test_backend_errors_keep_their_reason(h):
    h.fake.close()
    r = h.client.put("/api/crossfader", json={"value": 0.5})
    assert r.status_code == 409
    assert r.json() == {"reason": "Live is not running"}


def wait_for(check, seconds: float = 5.0) -> bool:
    """Whether `check()` came true within `seconds`."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.005)
    return bool(check())


def test_start_polls_live_on_a_thread_that_close_ends(h):
    ctx = h.app.state.ctx
    backend = ctx.backend
    events: list[dict] = []
    ctx.subscribe(events.append)
    assert backend._thread is None and events == []  # the harness does not start the backend: until it is, nothing polls and nothing is emitted
    backend.start()
    thread = backend._thread
    assert thread is not None and thread.is_alive() and thread.daemon and thread.name == "live-mirror"
    assert wait_for(lambda: {event["type"] for event in events} >= {"live", "meters"})  # the first poll says both
    state = next(event for event in events if event["type"] == "live")["state"]
    assert state["backend"] == "live" and (state["connected"], state["template_ok"], state["reason"]) == (True, True, None)
    assert (state["tempo"], state["quantize"], len(state["decks"])) == (128.0, 4, 8)  # read from the fake Live, not the defaults of a state nobody polled
    meters = next(event for event in events if event["type"] == "meters")
    assert meters == {"type": "meters", "meters": [0.0] * 8, "song_time": 0.0, "is_playing": False, "tempo": 128.0}
    assert any(call["type"] == "batch" for call in h.fake.calls)  # and it was the fake that was asked
    backend.start()  # a second start is not a second thread
    assert backend._thread is thread
    backend.close()
    assert not thread.is_alive()  # so nothing polls Live once the backend is closed


def test_a_command_live_refuses_answers_409_with_a_reason_that_says_so(h):
    h.fake.responses["set_crossfader"] = {"status": "error", "message": "The crossfader is mapped to a controller"}
    r = h.client.put("/api/crossfader", json={"value": 0.5})  # one command
    assert r.status_code == 409 and r.json() == {"reason": "Live refused: The crossfader is mapped to a controller"}
    h.fake.responses["set_track_volume"] = {"status": "error", "message": "Track is frozen"}
    r = h.client.put("/api/decks/0/volume", json={"value": 0.5})  # a batch of four
    assert r.status_code == 409 and r.json()["reason"].startswith("Live refused: batch failed at step 0 of 4: Track is frozen")
    assert h.params("set_crossfader") == [{"value": 0.5}]  # each was sent, and it was Live that said no


def test_pulling_files_from_a_live_that_fails_answers_409_with_a_reason_that_starts_live(h):
    h.fake.responses["get_session_snapshot"] = {"status": "error", "message": "No set is open"}
    r = h.client.post("/api/ingest/live")
    assert r.status_code == 409 and r.json() == {"reason": "Live: No set is open"}
    h.fake.close()
    r = h.client.post("/api/ingest/live")
    assert r.status_code == 409 and r.json()["reason"].startswith("Live: Can't reach Live at 127.0.0.1:")
