"""The engine backend itself: what it does at the start, on a tempo change, for the stored mix, and when the engine cannot be reached.

No test here opens a sound card. Every backend is handed `Engine(inprocess=True)`, with two exceptions: one test hands it an engine
process on the null device, to see a process die and come back, and the one backend that makes its own engine is given a class that
makes an in-process one whatever device it is asked for.
"""

import logging
import multiprocessing
import os
import re
import shutil
import signal
import sqlite3
import threading
import time
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fableton.app import create_app
from fableton.backend import BackendUnavailable, DeckLoadError
from fableton.config import Settings, load_settings
from fableton.context import build_context
from fableton.db import connect, migrate
from fableton.engine import backend as backend_module
from fableton.engine import client, decks
from fableton.engine.backend import QUANTIZE_TO_BEATS, EngineBackend
from fableton.engine.client import Engine, EngineUnavailable
from fableton.engine.mixer import BLOCK, bar_samples
from fableton.engine.persist import load_mixer_state
from fableton.engine.state import QUANTIZE_BEATS
from fableton.live.backend import LiveBackend
from tests.apiharness import Harness
from tests.engineharness import tempo_settled
from tests.test_engine_core import WAIT
from tests.test_engine_decks import BAR, SLOWER, STEMS, add_track, loops, refs, slot, spy_on_retempo, stand_in, tidy, wait_for  # noqa: F401 - `refs` and `tidy` are fixtures

FASTER = bar_samples(126.0)


@pytest.fixture
def make(tmp_path):
    """Makes engine backends on one data folder, each with a database connection of its own and (unless given one) an in-process engine, and closes them afterwards.

    Returns the backend and the list its events are appended to.
    """
    made: list[EngineBackend] = []

    def build(engine: Engine | None = None) -> tuple[EngineBackend, list[dict]]:
        settings = Settings(data_dir=tmp_path / "data", audio_device="null")
        conn = connect(settings.db_path)
        migrate(conn)
        events: list[dict] = []
        made.append(EngineBackend(settings, conn, events.append, Engine(inprocess=True) if engine is None else engine))
        return made[-1], events

    yield build
    for backend in made:
        backend.close()
        backend.conn.close()
    assert not [child for child in multiprocessing.active_children() if child.name == "fableton-engine"]  # closing a backend leaves no engine process behind


def went_down(engine: Engine, reason: str = "The audio engine stopped; restarting it") -> None:
    """Leave an in-process engine's state as a process that has died leaves it: not connected, with the reason. `engine.pump(0)` is its coming back."""
    with engine._lock:
        engine._went_down(reason)


def started(backend: EngineBackend) -> EngineBackend:
    """Start a backend and wait until it has given the engine the loaded slots, which `start` itself does not wait for."""
    backend.start()
    assert backend.restored.wait(WAIT)
    return backend


def loaded_then_closed(make, tmp_path: Path, refs, names=("a", "b", "c")) -> dict:
    """A backend that loaded one track onto scene 0 of each of the first decks and was closed, after which its loops were deleted:
    the next backend to start has every one of those slots to make again. Returns what the first had registered."""
    first, _ = make()
    started(first)
    for deck, name in enumerate(names):
        first.load(deck, 0, add_track(first.conn, tmp_path, refs, hash_=name))
    was = dict(first.engine.registered)
    first.close()
    for name in names:
        for path in (tmp_path / "stems" / name).glob("loop-*.wav"):
            path.unlink()
    return was


def hold_the_first_stretch(fake) -> threading.Event:
    """Make the stand-in's first stretch last until the event returned is set (5 s at the most, so that a test that goes wrong ends)."""
    go = threading.Event()

    def during():
        if len(fake.calls) == 1:
            go.wait(5.0)

    fake.during = during
    return go


def backend_threads() -> list[str]:
    """The names of the threads a backend or its engine has running."""
    return sorted(thread.name for thread in threading.enumerate() if thread.name.startswith("fableton-"))


# -- which backend -------------------------------------------------------------


def test_default_backend_is_engine(monkeypatch, tmp_path):
    for name in ("FABLETON_BACKEND", "FABLETON_AUDIO_DEVICE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FABLETON_DATA_DIR", str(tmp_path))
    settings = load_settings()
    assert (settings.backend, settings.audio_device) == ("engine", None)  # None is the system's default output
    assert settings.recordings_dir == tmp_path / "recordings"
    assert Settings(data_dir=tmp_path).backend == "engine"
    monkeypatch.setenv("FABLETON_AUDIO_DEVICE", "Scarlett 2i2")
    assert load_settings().audio_device == "Scarlett 2i2"
    monkeypatch.setenv("FABLETON_AUDIO_DEVICE", "")  # left empty, as `.env.example` has it
    assert load_settings().audio_device is None


def test_the_app_is_built_on_the_engine_unless_live_is_asked_for(tmp_path):
    engine = Engine(inprocess=True)
    ctx = build_context(Settings(data_dir=tmp_path / "data", audio_device="null"), start_worker=False, engine=engine)
    try:
        assert isinstance(ctx.backend, EngineBackend) and ctx.backend.name == "engine" and ctx.backend.engine is engine
        assert ctx.conn.execute("select count(*) from mixer_state").fetchone()[0] == 0  # the migration ran
    finally:
        ctx.backend.close()
        ctx.conn.close()
    with pytest.raises(ValueError, match="FABLETON_BACKEND must be 'engine' or 'live'"):
        build_context(Settings(data_dir=tmp_path / "other", backend="tape", audio_device="null"), start_worker=False)
    assert not (tmp_path / "other").exists()


def test_live_backend_still_selectable(tmp_path):  # Review Focus 6
    from tests.test_decks import add_track as add_live_track

    h = Harness(tmp_path)  # Settings(backend="live") and a stand-in for Live
    try:
        assert h.settings.backend == "live" and isinstance(h.app.state.ctx.backend, LiveBackend)
        assert h.client.get("/api/health").json() == {"ok": True, "backend": "live"}
        tid = add_live_track(h.conn, tmp_path, title="Full", hash_="full", stems=True)
        assert h.client.post("/api/decks/2/scenes/1/load", json={"track_id": tid}).status_code == 200
        h.fake.calls.clear()
        assert h.client.post("/api/cells/2/1/fire").json() == {"ok": True, "clips": 4}
        assert [(p["track_index"], p["clip_index"]) for p in h.params("fire_clip")] == [(8, 1), (9, 1), (10, 1), (11, 1)]  # the fire reached Live
        assert h.client.put("/api/quantize", json={"value": 6}).status_code == 200  # a triplet grid is Live's to take
        assert h.params("set_clip_trigger_quantization") == [{"value": 6}]
        with h.client.websocket_connect("/ws") as ws:
            assert ws.receive_json()["state"]["backend"] == "live"
    finally:
        h.close()


def test_the_backend_makes_its_engine_for_the_device_in_the_settings(tmp_path, monkeypatch):
    asked: list[str | None] = []

    class InProcess(Engine):
        """Notes the device it was asked for, and whatever that was runs in this process, with no sound card."""

        def __init__(self, device=None, on_change=None, on_meters=None):
            asked.append(device)
            super().__init__(on_change=on_change, on_meters=on_meters, inprocess=True)

    monkeypatch.setattr(backend_module, "Engine", InProcess)
    settings = Settings(data_dir=tmp_path / "data", audio_device="null")  # the one device name that could open no sound card even without the class above
    conn = connect(settings.db_path)
    migrate(conn)
    events: list[dict] = []
    backend = EngineBackend(settings, conn, events.append)
    try:
        assert asked == ["null"] and isinstance(backend.engine, InProcess)  # not the default output, which is what no device at all would mean
        started(backend)
        backend.crossfader(0.2)
        assert events and events[-2] == backend.state_message() and events[-2]["state"]["crossfader"] == 0.2  # it listens to the engine it made
        assert events[-1]["type"] == "meters"
    finally:
        backend.close()
        conn.close()


def test_quantize_map_covers_every_grid_the_engine_has():
    assert QUANTIZE_TO_BEATS == {0: 0, 1: 32, 2: 16, 3: 8, 4: 4, 5: 2, 7: 1}
    assert sorted(QUANTIZE_TO_BEATS.values()) == sorted(QUANTIZE_BEATS)  # so every state the engine can report has a value of Live's


# -- starting ------------------------------------------------------------------


def test_nothing_is_emitted_before_start(make):
    backend, events = make()
    backend.engine.send("crossfader", value=0.3)  # the engine has news before the backend has been started
    backend.engine.pump(BLOCK)
    assert events == []
    backend.start()
    backend.start()  # twice is fine
    assert backend.restored.wait(WAIT) and events == [{"type": "slots"}]  # the one message of a start: the slots, none here, are with the engine
    backend.crossfader(0.4)
    changes = [event for event in events if event["type"] == "live"]
    assert changes[-1] == backend.state_message() and changes[-1]["state"]["crossfader"] == 0.4
    backend.engine.pump(BLOCK)
    assert events[-1] == {"type": "meters", "meters": [0.0] * 8, "song_time": 0.0, "is_playing": False, "tempo": 128.0}


def test_slots_are_registered_on_start(make, tmp_path, refs, monkeypatch):
    first, _ = make()
    started(first)
    a, b = (add_track(first.conn, tmp_path, refs, hash_=name) for name in "ab")
    fake = stand_in(monkeypatch)
    first.tempo_debounce_s = 0.0
    assert first.load(0, 0, a)["stems_loaded"] == 4
    assert first.load(1, 2, b, phrase_index=1, bars=16, pitch=-2)["stems_loaded"] == 4
    row = slot(first.conn, 1, 2)
    assert (row["phrase_index"], row["bars"], row["pitch"]) == (1, 16, -2)
    first.tempo(124.0)
    folder = tmp_path / "stems"
    was = {(0, 0): (loops(folder / "a", bar=SLOWER), 8), (1, 2): (loops(folder / "b", bar=SLOWER, pitch=-2, phrase=1, bars=16), 16)}
    assert wait_for(lambda: first.engine.registered == was) and first.engine.latest().tempo == 124.0
    assert first.fire(0, 0) == 4
    first.engine.pump(BLOCK)
    assert first.engine.latest().decks[0].playing_scenes == [0]
    first.close()

    second, _ = make()
    assert second.engine.registered == {} and second.engine.latest().tempo == 128.0
    stretched = len(fake.calls)
    second.start()
    state = second.state_message()["state"]
    assert (state["tempo"], state["tempo_target"]) == (124.0, 124.0)  # the stored mix first, before `start` returns: it has the tempo the loops are cut for
    assert second.restored.wait(WAIT)  # the slots follow, behind the start
    assert second.engine.registered == was and len(fake.calls) == stretched  # every one comes back with the loops it had, and nothing is stretched
    state = second.state_message()["state"]
    assert state["is_playing"] is False and all(deck["playing_scenes"] == [] and deck["fired_scenes"] == [] for deck in state["decks"])  # nothing starts by itself
    assert not loops(folder / "a")[0].exists()  # and the loops for 128, which no slot plays now, were cleared out
    assert second.fire(0, 0) == 4


def test_start_does_not_wait_for_the_slots_and_a_fire_meanwhile_takes_its_turn(make, tmp_path, refs, monkeypatch):
    was = loaded_then_closed(make, tmp_path, refs)
    fake = stand_in(monkeypatch)
    go = hold_the_first_stretch(fake)
    second, events = make()
    second.start()
    assert second.engine.registered == {} and not go.is_set()  # it returned with the first slot still being stretched
    assert not second.restored.is_set() and wait_for(lambda: len(fake.calls) == 1)
    answers: list[int] = []
    firing = threading.Thread(target=lambda: answers.append(second.fire(2, 0)))  # a slot the restore has not got to
    firing.start()
    assert wait_for(decks._LOAD_LOCK._gate.locked)  # it has loops to make, and waits for the slot under way
    go.set()
    firing.join(WAIT)
    assert answers == [4]
    assert second.restored.wait(WAIT)
    assert fake.folders == ["a", "c", "b"]  # the fire went next, ahead of the slots still to restore, and its slot was not made a second time
    assert second.engine.registered == was and {"type": "slots"} in events
    second.engine.pump(BLOCK)
    assert second.engine.latest().decks[2].playing_scenes == [0]


def test_a_load_while_the_slots_are_being_restored_takes_its_turn(make, tmp_path, refs, monkeypatch):
    was = loaded_then_closed(make, tmp_path, refs, ("a", "b"))
    fake = stand_in(monkeypatch)
    go = hold_the_first_stretch(fake)
    second, _ = make()
    second.start()
    assert wait_for(lambda: len(fake.calls) == 1) and not go.is_set()
    other = add_track(second.conn, tmp_path, refs, hash_="d")
    answers: list[dict] = []
    loading = threading.Thread(target=lambda: answers.append(second.load(1, 0, other)))  # onto a slot the restore has not got to
    loading.start()
    assert wait_for(decks._LOAD_LOCK._gate.locked)
    go.set()
    loading.join(WAIT)
    assert answers and answers[0]["stems_loaded"] == 4
    assert second.restored.wait(WAIT)
    assert fake.folders == ["a", "d"]  # the track that was replaced was never made
    assert second.engine.registered == {(0, 0): was[(0, 0)], (1, 0): (loops(tmp_path / "stems" / "d"), 8)}
    assert [(row["deck"], row["track_id"], row["state"]) for row in second.conn.execute("select deck, track_id, state from engine_slots order by deck")] == [(0, 1, "ok"), (1, other, "ok")]


def test_a_tempo_change_while_the_slots_are_being_restored_leaves_every_slot_at_the_new_tempo(make, tmp_path, refs, monkeypatch):
    loaded_then_closed(make, tmp_path, refs)
    fake = stand_in(monkeypatch)
    go = hold_the_first_stretch(fake)
    second, _ = make()
    second.tempo_debounce_s = 0.0
    second.start()
    assert wait_for(lambda: len(fake.calls) == 1) and not go.is_set()
    second.tempo(124.0)
    assert wait_for(decks._LOAD_LOCK._gate.locked)  # the re-stretch waits for the slot under way
    go.set()
    assert second.restored.wait(WAIT) and wait_for(tempo_settled)
    folder = tmp_path / "stems"
    assert second.engine.registered == {(deck, 0): (loops(folder / name, bar=SLOWER), 8) for deck, name in enumerate("abc")}
    assert second.engine.latest().tempo == 124.0
    assert [job[2] for job in fake.calls[0]] == [8 * BAR] * 4  # the slot under way was being made for 128
    assert sorted(fake.folders[1:]) == ["a", "b", "c"] and all(job[2] == 8 * SLOWER for jobs in fake.calls[1:] for job in jobs)  # then each slot once for 124, by whichever of the two got to it first
    assert [row["state"] for row in second.conn.execute("select state from engine_slots order by deck")] == ["ok"] * 3
    assert not loops(folder / "a")[0].exists()  # and the restore, when it ended, cleared out what was made for 128


def test_close_while_the_slots_are_being_restored_returns_and_leaves_no_thread(make, tmp_path, refs, monkeypatch, caplog):
    loaded_then_closed(make, tmp_path, refs)
    fake = stand_in(monkeypatch)
    second, events = make()
    fake.during = lambda: wait_for(lambda: not second.engine.connected, 5.0)  # a stretch that is still going when the app closes: it cannot be stopped half way
    second.start()
    assert wait_for(lambda: len(fake.calls) == 1) and backend_threads() == ["fableton-engine-catch-up"]
    called = time.monotonic()
    second.close()
    assert time.monotonic() - called < 2.0  # it waited for the one stretch under way, which here ends when the engine closes, and no longer
    assert backend_threads() == []
    assert fake.folders == ["a"] and second.engine.registered == {}  # nothing more was made, and nothing registered
    assert [row["state"] for row in second.conn.execute("select state from engine_slots order by deck")] == ["ok"] * 3  # and no slot was failed for it
    assert {"type": "slots"} not in events and not [record for record in caplog.records if record.levelname in ("WARNING", "ERROR")]  # closing is not news


def test_a_slot_the_restore_cannot_make_is_failed_and_the_clients_are_told(make, tmp_path, refs, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="fableton.engine.backend")
    loaded_then_closed(make, tmp_path, refs, ("bad", "fine"))
    caplog.clear()  # what the first backend said at its own start
    stand_in(monkeypatch, fail={"bad"})
    second, events = make()
    second.start()
    assert wait_for(lambda: {"type": "slots"} in events, 5.0) and second.restored.is_set()  # told when the restore has ended, so that the grid shows the failed one
    assert [(row["deck"], row["state"]) for row in second.conn.execute("select deck, state from engine_slots order by deck")] == [(0, "failed"), (1, "ok")]
    assert second.engine.registered == {(1, 0): (loops(tmp_path / "stems" / "fine"), 8)}
    said =[record.getMessage() for record in caplog.records if record.name == "fableton.engine.backend"]
    assert said[0] == "Registering 2 loaded slots with the audio engine" and re.fullmatch(r"The loaded slots are with the audio engine: 1 registered \(\d+\.\d s\)", said[-1])


def test_a_restore_that_fails_is_logged_once_and_tried_again_only_when_the_engine_is_back(make, monkeypatch, caplog):
    backend, events = make()
    calls: list[int] = []
    real = decks.restore_slots

    def restore_slots(conn, engine):
        calls.append(len(calls))
        if len(calls) == 1:
            raise RuntimeError("the disk is full")
        real(conn, engine)

    monkeypatch.setattr(decks, "restore_slots", restore_slots)
    backend.start()  # the app still starts
    assert wait_for(lambda: {"type": "slots"} in events) and len(calls) == 1
    for value in (0.1, 0.2, 0.3):
        backend.crossfader(value)  # the engine reports changes, connected as it was all along
    time.sleep(0.1)
    assert len(calls) == 1 and not backend.restored.is_set()  # none of them had the restore run again
    errors = [record for record in caplog.records if record.levelname == "ERROR"]
    assert len(errors) == 1 and "the disk is full" in caplog.text
    went_down(backend.engine)
    backend.engine.pump(0)  # the engine is back, after having been down
    assert backend.restored.wait(WAIT) and len(calls) == 2


def test_mix_settings_survive_a_restart(make):
    first, _ = make()
    started(first)
    first.deck_volume(2, 0.5)
    first.crossfader(0.2)
    first.deck_mute(3, True)
    first.deck_solo(4, True)
    first.stem_mute(5, 1, True)
    first.quantize(3)
    first.tempo(126.0)
    first.close()  # within the second a save waits: closing saves

    second, _ = make()
    assert second.state_message()["state"]["crossfader"] == 0.5  # a new engine, as it starts
    second.start()
    state = second.state_message()["state"]  # with no waiting: the mix is applied before `start` returns
    assert (state["crossfader"], state["quantize"], state["tempo"], state["tempo_target"]) == (0.2, 3, 126.0, 126.0)
    assert state["decks"][2]["volume"] == 0.5 and state["decks"][3]["muted"] is True and state["decks"][4]["soloed"] is True
    assert state["decks"][5]["stems_muted"] == [False, True, False, False]


def test_a_burst_of_changes_is_saved_once_a_moment_later(make, monkeypatch):
    assert EngineBackend.save_delay_s == 1.0
    backend, events = make()
    backend.save_delay_s = 0.2
    saves: list[dict] = []
    real = backend_module.save_mixer_state
    monkeypatch.setattr(backend_module, "save_mixer_state", lambda conn, settings: (real(conn, settings), saves.append(settings)))  # noted once it is written
    started(backend)
    for step in range(10):
        backend.crossfader(step / 10)
    assert saves == [] and load_mixer_state(backend.conn) is None  # not yet
    assert wait_for(lambda: len(saves) == 1)
    assert saves[0] == backend.engine.settings() and load_mixer_state(backend.conn)["crossfader"] == 0.9  # the mix as it is when the save runs
    backend.deck_volume(0, 0.5)
    assert wait_for(lambda: len(saves) == 2) and load_mixer_state(backend.conn)["decks"][0]["volume"] == 0.5
    changes = len(events)
    backend.transport("start")  # a change of state that is not a change of mix
    assert len(events) > changes
    time.sleep(0.3)
    assert len(saves) == 2  # the mix is the one stored already: nothing is written


def test_a_save_that_fails_on_its_timer_is_logged_and_the_next_one_still_runs(make, monkeypatch, caplog):
    backend, _ = make()
    backend.save_delay_s = 0.01
    started(backend)
    unhandled: list = []
    monkeypatch.setattr(threading, "excepthook", unhandled.append)
    real = backend_module.save_mixer_state

    def full(conn, settings):
        raise RuntimeError("the disk is full")

    monkeypatch.setattr(backend_module, "save_mixer_state", full)
    backend.crossfader(0.2)
    assert wait_for(lambda: "Could not save the mix" in caplog.text)
    assert "the disk is full" in caplog.text and unhandled == []  # said by the backend, not left to whatever hears a thread's last words
    monkeypatch.setattr(backend_module, "save_mixer_state", real)
    backend.crossfader(0.3)
    assert wait_for(lambda: (load_mixer_state(backend.conn) or {}).get("crossfader") == 0.3)


def test_a_last_save_that_fails_still_closes_the_engine_and_ends_the_threads(make, monkeypatch):
    backend, _ = make()
    backend.save_delay_s = backend.tempo_debounce_s = 5.0
    started(backend)
    backend.crossfader(0.2)  # a save is on its way
    backend.tempo(124.0)  # and a re-stretch
    assert backend_threads() == ["fableton-engine-catch-up", "fableton-mix-save", "fableton-tempo"]

    def full(conn, settings):
        raise RuntimeError("the disk is full")

    monkeypatch.setattr(backend_module, "save_mixer_state", full)
    with pytest.raises(RuntimeError, match="the disk is full"):
        backend.close()
    assert backend.engine.latest().reason == "The audio engine is closed" and backend_threads() == []


def test_the_app_closes_its_database_when_the_backend_fails_to_close(tmp_path, monkeypatch):
    app = create_app(Settings(data_dir=tmp_path / "data", audio_device="null"), start_worker=False, engine=Engine(inprocess=True))
    ctx = app.state.ctx
    conn = ctx.conn  # this thread's connection: one of those the app holds open

    def full(conn, settings):
        raise RuntimeError("the disk is full")

    with pytest.raises(RuntimeError, match="the disk is full"):
        with TestClient(app):  # the app's lifespan: at its end the backend is closed, then the database
            ctx.backend.start()
            ctx.backend.crossfader(0.2)  # a change the backend saves as it closes
            monkeypatch.setattr(backend_module, "save_mixer_state", full)
    assert ctx.backend.engine.latest().reason == "The audio engine is closed" and backend_threads() == []
    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
        conn.execute("select 1")  # the backend's failure did not leave the connections open


def test_a_stored_mix_is_kept_when_the_engine_cannot_be_given_it(make, caplog):
    first, _ = make()
    started(first)
    first.crossfader(0.2)
    first.close()

    down = Engine(inprocess=True)
    down.close()
    second, _ = make(down)
    second.start()  # the app still starts
    assert "The audio engine is closed" in caplog.text
    assert second.state_message()["state"]["connected"] is False
    second.close()
    assert load_mixer_state(second.conn)["crossfader"] == 0.2  # not written over with the mix of an engine that never had it


def test_what_the_engine_missed_at_the_start_is_given_to_it_when_it_is_back(make, tmp_path, refs, monkeypatch, caplog):
    first, _ = make()
    started(first)
    first.load(0, 0, add_track(first.conn, tmp_path, refs))
    first.crossfader(0.2)
    first.close()

    second, _ = make()
    engine = second.engine
    down = [True]
    apply_settings = engine.apply_settings

    def unreachable(settings):
        if down[0]:
            raise EngineUnavailable("Can't start the audio engine: simulated")
        apply_settings(settings)

    monkeypatch.setattr(engine, "apply_settings", unreachable)
    went_down(engine, "Can't start the audio engine: simulated")
    second.start()  # does not raise
    assert "simulated" in caplog.text
    assert engine.registered == {} and second.state_message()["state"]["connected"] is False
    down[0] = False
    engine.pump(0)  # the engine reports in
    assert second.restored.wait(WAIT)
    assert engine.registered == {(0, 0): (loops(tmp_path / "stems" / "h1"), 8)}
    assert second.state_message()["state"]["crossfader"] == 0.2  # with the mix, which went in first


def test_a_tempo_asked_for_before_the_stored_mix_could_be_applied_outlives_the_stored_one(make, monkeypatch):
    first, _ = make()
    started(first)
    first.crossfader(0.2)
    first.tempo(124.0)
    first.close()

    second, _ = make()
    second.tempo_debounce_s = 0.0
    engine = second.engine
    down = [True]
    apply_settings = engine.apply_settings

    def unreachable(settings):
        if down[0]:
            raise EngineUnavailable("Can't start the audio engine: simulated")
        apply_settings(settings)

    monkeypatch.setattr(engine, "apply_settings", unreachable)
    went_down(engine, "Can't start the audio engine: simulated")
    second.start()
    engine.pump(0)  # the engine reports in and takes commands again, but (here) the stored mix still cannot be given to it
    second.tempo(130.0)  # asked for while the stored mix, which has 124, is still waiting to go in
    assert wait_for(lambda: engine.latest().tempo == 130.0)
    down[0] = False
    went_down(engine)
    engine.pump(0)  # the engine reports in
    assert wait_for(lambda: second.state_message()["state"]["crossfader"] == 0.2)  # the stored mix is applied now,
    state = second.state_message()["state"]
    assert (state["tempo_target"], state["tempo"]) == (130.0, 130.0)  # all but its tempo: the one asked for since is newer


# -- changing tempo ------------------------------------------------------------


def test_ten_nudges_run_one_retempo_for_the_last_value(make, tmp_path, refs, monkeypatch):  # Review Focus 3
    assert EngineBackend.tempo_debounce_s == 0.3
    backend, _ = make()
    started(backend)
    for deck, name in enumerate("ab"):
        backend.load(deck, 0, add_track(backend.conn, tmp_path, refs, hash_=name))
    fake = stand_in(monkeypatch)
    recorded: list[float] = []
    real = decks.retempo
    monkeypatch.setattr(decks, "retempo", lambda conn, engine, tempo, is_current: (recorded.append(tempo), real(conn, engine, tempo, is_current))[1])
    backend.tempo_debounce_s = 0.25
    for bpm in range(120, 130):
        backend.tempo(bpm)
        assert backend.state_message()["state"]["tempo_target"] == float(bpm)  # each is noted at once
    last = bar_samples(129.0)
    folder = tmp_path / "stems"
    assert wait_for(lambda: backend.engine.registered == {(0, 0): (loops(folder / "a", bar=last), 8), (1, 0): (loops(folder / "b", bar=last), 8)})
    assert wait_for(tempo_settled)
    assert recorded == [129.0]  # one re-stretch, for the last value
    assert fake.folders == ["a", "b"] and all(job[2] == 8 * last for jobs in fake.calls for job in jobs)  # and no loop was cut for a tempo on the way
    assert backend.engine.latest().tempo == 129.0


def test_a_newer_request_supersedes_a_running_retempo(make, tmp_path, refs, monkeypatch):  # Review Focus 3
    backend, _ = make()
    started(backend)
    engine = backend.engine
    for deck, name in enumerate("abc"):
        backend.load(deck, 0, add_track(backend.conn, tmp_path, refs, hash_=name))
    assert backend.fire(0, 0) == 4
    engine.pump(BLOCK)
    fake = stand_in(monkeypatch)
    told: list = []
    spy_on_retempo(engine, monkeypatch, told)
    register = engine.register
    registered: list[Path] = []
    monkeypatch.setattr(engine, "register", lambda deck, scene, paths, bars: (registered.extend(path for path in paths or [] if path), register(deck, scene, paths, bars))[1])
    backend.tempo_debounce_s = 0.0

    def a_newer_request_arrives():
        if len(fake.calls) == 1:  # while the playing deck is being stretched for 124
            backend.tempo(126.0)

    fake.during = a_newer_request_arrives
    backend.tempo(124.0)
    folder = tmp_path / "stems"
    final = {(deck, 0): (loops(folder / name, bar=FASTER), 8) for deck, name in enumerate("abc")}
    assert wait_for(lambda: engine.registered == final) and wait_for(tempo_settled)
    assert fake.folders == ["a", "a", "b", "c"]  # the one under way for 124 was finished and dropped; then all three for 126
    assert [job[2] for job in fake.calls[0]] == [8 * SLOWER] * 4 and all(job[2] == 8 * FASTER for jobs in fake.calls[1:] for job in jobs)
    assert told == [("engine.retempo", 126.0, {(0, 0): final[(0, 0)]})]  # the engine never heard of 124
    assert registered and all(f"-{FASTER}-" in path.name for path in registered)  # and no loop cut for it was registered
    engine.pump(2 * BAR)
    state = engine.latest()
    assert (state.tempo, state.tempo_target) == (126.0, 126.0) and state.decks[0].playing_scenes == [0]


def test_a_tempo_the_engine_took_and_then_missed_runs_again_when_it_is_back(make, monkeypatch, caplog):
    backend, events = make()
    backend.tempo_debounce_s = 0.01
    started(backend)
    engine = backend.engine
    calls: list[tuple[float, bool]] = []
    real = decks.retempo

    def retempo(conn, eng, tempo, is_current):
        if not calls:
            went_down(eng)  # the engine goes away after it took the tempo, before it has been given the loops
        calls.append((tempo, eng.connected))
        if not eng.connected:
            raise EngineUnavailable("The audio engine stopped; restarting it")
        real(conn, eng, tempo, is_current)

    monkeypatch.setattr(decks, "retempo", retempo)
    backend.tempo(126.0)  # taken: the engine is there
    assert backend.state_message()["state"]["tempo_target"] == 126.0
    assert wait_for(lambda: calls == [(126.0, False)])
    time.sleep(0.1)
    assert calls == [(126.0, False)] and "126" in caplog.text  # it is not tried over and over while the engine is away
    with pytest.raises(BackendUnavailable, match="The audio engine stopped; restarting it"):
        backend.tempo(122.0)  # and while it is away no other tempo is taken
    assert backend.state_message()["state"]["tempo_target"] == 126.0
    engine.pump(0)  # the engine is back
    assert wait_for(lambda: engine.latest().tempo == 126.0) and wait_for(tempo_settled)
    assert calls == [(126.0, False), (126.0, True)]  # the one it took ran again, once
    assert events.count({"type": "slots"}) == 3  # after the start, and after each of the two runs


# -- an engine process that dies -------------------------------------------------


def test_an_engine_process_that_dies_is_refused_then_given_what_it_missed(make, tmp_path, refs, monkeypatch, caplog):  # Review Focus 5
    monkeypatch.setattr(client, "RESTART_S", 1.0)  # how long a dead process stays down: here long enough for the writes below, and the re-stretch, to find it down
    backend, _ = make(Engine(device="null"))  # an engine process, with no sound card
    backend.tempo_debounce_s = 0.0
    started(backend)
    engine = backend.engine
    assert wait_for(lambda: engine.connected, WAIT)
    backend.load(0, 0, add_track(backend.conn, tmp_path, refs))
    backend.crossfader(0.2)
    stand_in(monkeypatch)
    asked: list[float] = []
    real = decks.retempo

    def retempo(conn, eng, tempo, is_current):
        if not asked:  # the first re-stretch gets going only when the process has died
            assert wait_for(lambda: not eng.connected, WAIT)
        asked.append(tempo)
        real(conn, eng, tempo, is_current)

    monkeypatch.setattr(decks, "retempo", retempo)
    backend.tempo(126.0)  # taken: the engine is up
    first = engine.pid
    os.kill(first, signal.SIGKILL)
    assert wait_for(lambda: not engine.connected, WAIT)
    called = time.monotonic()
    with pytest.raises(BackendUnavailable, match="The audio engine stopped; restarting it"):
        backend.crossfader(0.9)
    with pytest.raises(BackendUnavailable, match="The audio engine stopped; restarting it"):
        backend.tempo(120.0)
    assert time.monotonic() - called < 0.25  # refused at once: no write waits for the engine
    state = backend.state_message()["state"]
    assert (state["connected"], state["tempo_target"], state["tempo"]) == (False, 126.0, 128.0)  # the tempo it took stands, and the one it refused left no trace
    assert wait_for(lambda: engine.connected, WAIT) and engine.pid not in (None, first)
    assert wait_for(lambda: engine.latest().tempo == 126.0, WAIT)  # the re-stretch ran again, by itself
    assert wait_for(lambda: engine.registered == {(0, 0): (loops(tmp_path / "stems" / "h1", bar=FASTER), 8)}, WAIT)
    assert wait_for(lambda: backend.state_message()["state"]["crossfader"] == 0.2, WAIT)  # the mix it had, without the write that was refused
    assert "could not be given its loops for 126 BPM" in caplog.text and asked == [126.0, 126.0]  # it did find the engine down the first time
    assert backend.fire(0, 0) == 4
    assert wait_for(lambda: engine.latest().decks[0].playing_scenes == [0], WAIT)


def test_a_tempo_is_refused_while_the_engine_process_is_not_responding(make):
    engine = Engine(device="null")  # never started, so there is no process: the link below stands for one that is alive and has gone silent
    backend, _ = make(engine)
    link = types.SimpleNamespace(up=True, pid=4242, proc=types.SimpleNamespace(is_alive=lambda: True), heard_at=100.0, opening=False, silent=False, heard=True)
    engine._link = link
    try:
        assert engine._judge(link, 100.0 + client.SILENT_S, 0.1) == "up" and link.silent is True  # the watcher's own verdict: not responding
        assert engine.pid == 4242 and engine.latest().reason == client.NOT_RESPONDING  # there is a process, and nothing can be sent to it
        with pytest.raises(BackendUnavailable, match="The audio engine is not responding"):
            backend.tempo(120.0)
        assert backend.state_message()["state"]["tempo_target"] == 128.0 and tempo_settled()  # the tempo was not noted, and no re-stretch is waiting
    finally:
        engine._link = None


# -- refusals ------------------------------------------------------------------


def test_an_engine_that_cannot_take_a_command_is_a_refusal_with_its_reason(make, tmp_path, refs):
    backend, _ = make()
    started(backend)
    tid = add_track(backend.conn, tmp_path, refs)
    backend.load(0, 0, tid)
    backend.engine.close()
    commands = (
        lambda: backend.fire(0, 0),
        lambda: backend.stop(0, 0),
        lambda: backend.fire_scene(0),
        lambda: backend.stem_mute(0, 0, True),
        lambda: backend.deck_volume(0, 0.5),
        lambda: backend.deck_mute(0, True),
        lambda: backend.deck_solo(0, True),
        lambda: backend.crossfader(0.5),
        lambda: backend.quantize(4),
        lambda: backend.tempo(126.0),
        lambda: backend.transport("start"),
        lambda: backend.transport("stop"),
        lambda: backend.transport("stop_all"),
        lambda: backend.record("start"),
        lambda: backend.record("stop"),
        lambda: backend.load(1, 0, tid),
        lambda: backend.clear(0, 0),
    )
    for command in commands:
        with pytest.raises(BackendUnavailable, match="The audio engine is closed"):
            command()
    assert backend.fire(5, 5) == 0 and backend.stop(5, 5) == 0  # an empty slot has nothing to send
    assert slot(backend.conn, 0, 0)["state"] == "ok" and slot(backend.conn, 1, 0) is None
    assert backend.state_message()["state"]["tempo_target"] == 128.0 and tempo_settled()  # the tempo was not noted, and no re-stretch is waiting


def test_what_the_engine_cannot_do_is_refused_not_an_error(make, tmp_path):
    backend, _ = make()
    started(backend)
    with pytest.raises(BackendUnavailable, match="Pulling files from a Live set needs the Live backend"):
        backend.import_files()
    with pytest.raises(BackendUnavailable, match="Unknown transport action rewind"):  # the routes refuse these first; here they must not become a 500
        backend.transport("rewind")
    with pytest.raises(BackendUnavailable, match="Unknown record action pause"):
        backend.record("pause")
    with pytest.raises(ValueError, match="The engine launches on straight grids: off, 1/4, 1/2, 1, 2, 4 or 8 bars"):
        backend.quantize(6)
    with pytest.raises(DeckLoadError, match="No track 99"):  # passed on as it is
        backend.load(0, 0, 99)
    with pytest.raises(ValueError, match="20 to 999"):
        backend.tempo(5)
    assert backend.state_message()["state"]["tempo_target"] == 128.0
    (tmp_path / "data" / "recordings").write_text("in the way")
    with pytest.raises(BackendUnavailable, match="recordings"):
        backend.record("start")
    assert backend.state_message()["state"]["recording"] is False
    backend.close()
    with pytest.raises(BackendUnavailable, match="The audio engine is closed"):
        backend.tempo(120.0)


def test_reload_pending_raises_nothing_on_the_job_workers_thread(make, tmp_path, refs, caplog):
    backend, events = make()
    started(backend)
    events.clear()  # the start has said its piece about the slots
    tid = add_track(backend.conn, tmp_path, refs, stems=False)
    backend.load(0, 0, tid)
    backend.reload_pending(tid + 1)  # no slot holds that track
    assert {"type": "slots"} not in events

    stems_dir = tmp_path / "stems" / "h1"
    stems_dir.mkdir(parents=True)
    backend.conn.execute("update tracks set stems_state = 'ready', stems_dir = ? where id = ?", (str(stems_dir), tid))
    was = dict(backend.engine.registered)
    backend.reload_pending(tid)  # the separation says it is done, and its files are not there
    assert "stays on the full mix" in caplog.text and "File not found: vocals.wav" in caplog.text
    row = slot(backend.conn, 0, 0)
    assert (row["state"], row["stems_loaded"]) == ("ok", 1) and backend.engine.registered == was and {"type": "slots"} not in events  # a load that fails takes nothing from a loaded slot

    for name in STEMS:
        shutil.copyfile(refs.source[128.0], stems_dir / f"{name}.wav")
        shutil.copyfile(refs.first[128.0], stems_dir / f"phrase-0-{name}.wav")
    backend.engine.close()
    backend.reload_pending(tid)  # the engine cannot be told
    assert "The audio engine is closed" in caplog.text
    row = slot(backend.conn, 0, 0)
    assert (row["state"], row["stems_loaded"]) == ("ok", 1) and {"type": "slots"} not in events  # left on the full mix, to take the stems when it is next fired

    backend.close()
    backend.conn.close()
    backend.reload_pending(tid)  # a separation that ends after the app has closed, and its database with it
