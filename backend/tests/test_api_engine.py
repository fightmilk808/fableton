"""The HTTP API on the engine backend, against an engine in this process: the same routes, bodies and replies as on Live.

The tracks are at the session's own tempo, 128, where a loop is its slice trimmed to length with no call to the stretcher. Where a test
changes the tempo or the pitch, the stretcher is replaced by `stand_in`.
"""

import re
import shutil
import threading
from dataclasses import fields
from pathlib import Path

import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from fableton.app import create_app
from fableton.auth import ensure_token
from fableton.config import Settings
from fableton.db import connect
from fableton.engine import decks
from fableton.engine.backend import QUANTIZE_TO_BEATS
from fableton.engine.client import Engine
from fableton.engine.mixer import BLOCK, bar_samples
from fableton.engine.persist import load_mixer_state
from fableton.live.mirror import DeckState, LiveState
from tests.engineharness import EngineHarness, tempo_settled
from tests.test_engine_decks import BAR, SLOWER, STEMS, add_track, loops, refs, slot, spy_on_send, stand_in, tidy, wait_for  # noqa: F401 - `refs` and `tidy` are fixtures

ADDED = {"backend", "tempo_target", "crossfader", "device", "last_recording", "underruns"}  # what the engine's state message has beside Live's fields


@pytest.fixture
def h(tmp_path):
    harness = EngineHarness(tmp_path)
    yield harness
    harness.close()


def load(h, deck: int, scene: int, track_id: int, **more) -> dict:
    r = h.client.post(f"/api/decks/{deck}/scenes/{scene}/load", json={"track_id": track_id, **more})
    assert r.status_code == 200, r.text
    return r.json()


def stems_arrive(h, tmp_path: Path, refs, track_id: int, hash_: str = "h1") -> Path:
    """The track's separation has finished: its four stems are in a folder of their own, and its row says so."""
    stems_dir = tmp_path / "stems" / hash_
    stems_dir.mkdir(parents=True)
    for name in STEMS:
        shutil.copyfile(refs.source[128.0], stems_dir / f"{name}.wav")
    h.conn.execute("update tracks set stems_state = 'ready', stems_dir = ? where id = ?", (str(stems_dir), track_id))
    return stems_dir


# -- launching -----------------------------------------------------------------


def test_fire_cell_plays_after_the_bar(h, tmp_path, refs):
    tid = add_track(h.conn, tmp_path, refs)
    assert load(h, 0, 0, tid) == {"deck": 0, "scene": 0, "track_id": tid, "stems_loaded": 4, "pending_stems": False}
    assert h.client.post("/api/transport/start").status_code == 200
    h.engine.pump(BLOCK)  # the clock is running, a block into its first bar
    r = h.client.post("/api/cells/0/0/fire")
    assert r.status_code == 200 and r.json() == {"ok": True, "clips": 4}
    deck = h.state()["decks"][0]
    assert (deck["fired_scenes"], deck["playing_scenes"]) == ([0], [])  # waiting for the bar line
    h.engine.pump(h.engine.bar)
    state = h.state()
    assert (state["decks"][0]["fired_scenes"], state["decks"][0]["playing_scenes"]) == ([], [0])
    assert state["decks"][0]["meter"] > 0.1 and state["is_playing"] is True and state["reason"] is None


def test_stop_cell_and_scene_fire(h, tmp_path, refs):
    for deck, name in enumerate("ab"):
        load(h, deck, 0, add_track(h.conn, tmp_path, refs, hash_=name))
    r = h.client.post("/api/scenes/0/fire")
    assert r.status_code == 200 and r.json() == {"ok": True}
    h.engine.pump(BLOCK)
    assert [deck["playing_scenes"] for deck in h.state()["decks"][:3]] == [[0], [0], []]
    r = h.client.post("/api/cells/0/0/stop")
    assert r.status_code == 200 and r.json() == {"ok": True, "clips": 4}
    h.engine.pump(h.engine.bar)  # a stop waits for the bar line too
    assert [deck["playing_scenes"] for deck in h.state()["decks"][:2]] == [[], [0]]
    assert h.client.post("/api/cells/5/5/stop").json() == {"ok": True, "clips": 0}  # nothing there to stop
    assert h.client.post("/api/scenes/9/fire").status_code == 422 and h.client.post("/api/cells/8/0/fire").status_code == 422


def test_fire_pending_slot_plays_the_full_mix(h, tmp_path, refs):
    tid = add_track(h.conn, tmp_path, refs, stems=False)
    assert load(h, 1, 0, tid) == {"deck": 1, "scene": 0, "track_id": tid, "stems_loaded": 1, "pending_stems": True}
    r = h.client.post("/api/cells/1/0/fire")
    assert r.status_code == 200 and r.json() == {"ok": True, "clips": 1}
    h.engine.pump(BLOCK)
    deck = h.state()["decks"][1]
    assert deck["playing_scenes"] == [0] and deck["meter"] > 0.1


def test_fire_empty_slot_is_a_noop_and_failed_slot_is_409(h, tmp_path, refs, monkeypatch):
    sent = spy_on_send(h.engine, monkeypatch)
    r = h.client.post("/api/cells/5/5/fire")
    assert r.status_code == 200 and r.json() == {"ok": True, "clips": 0}
    assert sent == [] and h.state()["is_playing"] is False  # nothing was sent, so the clock was not started either
    load(h, 0, 0, add_track(h.conn, tmp_path, refs))
    h.conn.execute("update engine_slots set state = 'failed'")
    r = h.client.post("/api/cells/0/0/fire")
    assert r.status_code == 409 and "reload" in r.json()["reason"].lower()
    assert sent == []


def test_fire_scene_skips_a_slot_whose_source_is_gone(h, tmp_path, refs):  # Review Focus 2
    for deck, name in enumerate(("a", "gone", "c")):
        load(h, deck, 0, add_track(h.conn, tmp_path, refs, hash_=name))
    shutil.rmtree(tmp_path / "stems" / "gone")  # its stems, and everything cut from them
    events: list[dict] = []
    h.ctx.subscribe(events.append)
    r = h.client.post("/api/scenes/0/fire")
    assert r.status_code == 200 and r.json() == {"ok": True}
    assert [(row["deck"], row["state"]) for row in h.conn.execute("select deck, state from engine_slots order by deck")] == [(0, "ok"), (1, "failed"), (2, "ok")]
    assert {"type": "slots"} in events  # the clients are told to look at the slots again: one of them is failed now
    assert [row["state"] for row in h.client.get("/api/slots").json()] == ["ok", "failed", "ok"]
    h.engine.pump(BLOCK)
    state = h.state()
    assert [deck["playing_scenes"] for deck in state["decks"][:3]] == [[0], [], [0]]  # the rest of the scene plays
    r = h.client.post("/api/cells/1/0/fire")
    assert r.status_code == 409 and "reload" in r.json()["reason"].lower()


def test_a_fire_that_fails_its_slot_tells_the_clients(h, tmp_path, refs):
    load(h, 0, 0, add_track(h.conn, tmp_path, refs))
    shutil.rmtree(tmp_path / "stems" / "h1")
    events: list[dict] = []
    h.ctx.subscribe(events.append)
    r = h.client.post("/api/cells/0/0/fire")
    assert r.status_code == 409 and r.json() == {"reason": "File not found: vocals.wav"}
    assert {"type": "slots"} in events and [row["state"] for row in h.client.get("/api/slots").json()] == ["failed"]


def test_fire_after_tempo_change_stretches_on_demand(h, tmp_path, refs, monkeypatch):  # Review Focus 2
    for deck, name in enumerate("ab"):
        load(h, deck, 0, add_track(h.conn, tmp_path, refs, hash_=name))
    fake = stand_in(monkeypatch)

    def hold_the_first_slot_until_the_fire_is_waiting():
        if len(fake.calls) == 1:
            assert wait_for(decks._LOAD_LOCK._gate.locked)

    fake.during = hold_the_first_slot_until_the_fire_is_waiting
    h.backend.tempo_debounce_s = 0.0
    assert h.client.put("/api/tempo", json={"bpm": 124}).status_code == 200
    assert wait_for(lambda: len(fake.calls) == 1)  # the tempo change is on its first slot; the second still has only its loops for 128
    assert h.engine.latest().tempo == 124.0 and (1, 0) not in h.engine.registered  # and the engine, with nothing playing, has switched already
    r = h.client.post("/api/cells/1/0/fire")
    assert r.status_code == 200 and r.json() == {"ok": True, "clips": 4}
    assert fake.folders == ["a", "b"]  # stretched for the fire, as soon as the slot under way was done
    assert h.engine.registered[(1, 0)] == (loops(tmp_path / "stems" / "b", bar=SLOWER), 8)
    h.engine.pump(BLOCK)
    state = h.state()
    assert state["tempo"] == 124.0 and state["decks"][1]["playing_scenes"] == [0] and state["reason"] is None  # late, but in time
    assert wait_for(tempo_settled) and set(h.engine.registered) == {(0, 0), (1, 0)}
    assert fake.folders == ["a", "b"]  # and the tempo change, when it got to that slot, found it done


# -- mixing --------------------------------------------------------------------


def test_stem_mute_deck_volume_mute_solo_crossfader(h):
    assert h.client.put("/api/decks/1/stems/2/mute", json={"on": True}).status_code == 200
    assert h.client.put("/api/decks/0/volume", json={"value": 0.5}).status_code == 200
    assert h.client.put("/api/decks/7/mute", json={"on": True}).status_code == 200
    assert h.client.put("/api/decks/6/solo", json={"on": True}).status_code == 200
    assert h.client.put("/api/crossfader", json={"value": 0.25}).status_code == 200
    state = h.state()
    assert state["decks"][1]["stems_muted"] == [False, False, True, False] and state["decks"][0]["volume"] == 0.5
    assert state["decks"][7]["muted"] is True and state["decks"][6]["soloed"] is True and state["crossfader"] == 0.25
    assert [deck["muted"] for deck in state["decks"][:7]] == [False] * 7 and [deck["soloed"] for deck in state["decks"][:6]] == [False] * 6
    assert h.client.put("/api/decks/7/mute", json={"on": False}).status_code == 200
    assert h.state()["decks"][7]["muted"] is False
    for call in (lambda: h.client.put("/api/crossfader", json={"value": 1.5}), lambda: h.client.put("/api/decks/0/volume", json={"value": -0.1}), lambda: h.client.put("/api/decks/0/stems/4/mute", json={"on": True})):
        assert call().status_code == 422
    assert h.state()["crossfader"] == 0.25


def test_quantize_keeps_lives_values(h):
    assert h.state()["quantize"] == 4 and h.engine.latest().quantize == 4  # one bar, under either name
    assert h.client.put("/api/quantize", json={"value": 1}).status_code == 200
    assert h.state()["quantize"] == 1 and h.engine.latest().quantize == 32  # 8 bars
    for value, beats in QUANTIZE_TO_BEATS.items():
        assert h.client.put("/api/quantize", json={"value": value}).status_code == 200
        assert (h.state()["quantize"], h.engine.latest().quantize) == (value, beats)
    r = h.client.put("/api/quantize", json={"value": 6})  # a triplet grid
    assert r.status_code == 422 and r.json() == {"reason": "The engine launches on straight grids: off, 1/4, 1/2, 1, 2, 4 or 8 bars"}
    assert h.client.put("/api/quantize", json={"value": 13}).status_code == 422 and h.client.put("/api/quantize", json={"value": 14}).status_code == 422
    assert h.state()["quantize"] == 7


def test_tempo_sets_target_then_switches(h, tmp_path, refs, monkeypatch):
    load(h, 0, 0, add_track(h.conn, tmp_path, refs))
    assert h.client.post("/api/cells/0/0/fire").status_code == 200
    h.engine.pump(BLOCK)
    stand_in(monkeypatch)
    events: list[dict] = []
    h.ctx.subscribe(events.append)
    h.backend.tempo_debounce_s = 0.05
    assert h.client.put("/api/tempo", json={"bpm": 126}).status_code == 200
    state = h.state()
    assert (state["tempo_target"], state["tempo"]) == (126.0, 128.0)  # noted at once; the engine plays on at 128 until it has the loops
    assert wait_for(lambda: h.engine.registered.get((0, 0)) == (loops(tmp_path / "stems" / "h1", bar=bar_samples(126.0)), 8))  # after the debounce
    assert wait_for(tempo_settled) and {"type": "slots"} in events  # when the re-stretch is over the clients look at the slots again: one it could not make would be failed
    h.engine.pump(2 * BAR)  # past the next bar line, where it switches
    state = h.state()
    assert state["tempo"] == pytest.approx(126.0, abs=0.001) and state["tempo_target"] == 126.0
    assert state["decks"][0]["playing_scenes"] == [0] and state["reason"] is None
    assert h.client.put("/api/tempo", json={"bpm": 10}).status_code == 422
    assert h.state()["tempo_target"] == 126.0


def test_transport_start_stop_stop_all(h, tmp_path, refs):
    load(h, 0, 0, add_track(h.conn, tmp_path, refs))
    assert h.client.post("/api/transport/start").status_code == 200
    assert h.state()["is_playing"] is True
    assert h.client.post("/api/cells/0/0/fire").status_code == 200
    h.engine.pump(h.engine.bar + BLOCK)
    state = h.state()
    assert state["decks"][0]["playing_scenes"] == [0] and state["song_time"] > 4.0
    assert h.client.post("/api/transport/stop").status_code == 200
    h.engine.pump(BLOCK)  # the fade-out
    state = h.state()
    assert state["is_playing"] is False and state["song_time"] == 0.0
    assert (state["decks"][0]["playing_scenes"], state["decks"][0]["fired_scenes"]) == ([], [0])  # silent, and armed for the next start
    assert h.client.post("/api/transport/start").status_code == 200
    h.engine.pump(BLOCK)
    assert h.state()["is_playing"] is True and h.state()["decks"][0]["playing_scenes"] == [0]  # from the top
    assert h.client.post("/api/transport/stop_all").status_code == 200
    h.engine.pump(h.engine.bar)
    state = h.state()
    assert (state["decks"][0]["playing_scenes"], state["decks"][0]["fired_scenes"]) == ([], [])
    assert state["is_playing"] is True  # every clip stopped on the bar line; the clock runs on
    r = h.client.post("/api/transport/rewind")
    assert r.status_code == 409 and r.json() == {"reason": "Unknown transport action rewind"}


def test_record_start_stop_writes_a_flac_in_recordings(h, tmp_path):
    assert h.state()["recording"] is False and h.state()["last_recording"] is None
    assert h.client.post("/api/record/start").status_code == 200
    assert h.state()["recording"] is True
    h.engine.pump(4 * BLOCK)
    assert h.client.post("/api/record/stop").status_code == 200
    state = h.state()
    assert state["recording"] is False and state["reason"] is None
    path = Path(state["last_recording"])
    assert path.parent == tmp_path / "data" / "recordings" and re.fullmatch(r"fableton-\d{8}-\d{6}\.flac", path.name)
    info = sf.info(path)
    assert (info.format, info.subtype, info.samplerate, info.channels, info.frames) == ("FLAC", "PCM_24", 44100, 2, 4 * BLOCK)
    r = h.client.post("/api/record/pause")
    assert r.status_code == 409 and r.json() == {"reason": "Unknown record action pause"}


# -- loading -------------------------------------------------------------------


def test_load_sixteen_bars(h, tmp_path, refs):
    tid = add_track(h.conn, tmp_path, refs)
    assert load(h, 0, 0, tid, bars=16)["stems_loaded"] == 4
    paths, bars = h.engine.registered[(0, 0)]
    assert bars == 16 and paths == loops(tmp_path / "stems" / "h1", bars=16)
    assert [sf.info(path).frames for path in paths] == [16 * h.engine.bar] * 4  # 16 bars of the session grid
    assert slot(h.conn, 0, 0)["bars"] == 16
    assert h.client.post("/api/decks/1/scenes/0/load", json={"track_id": tid, "bars": 12}).status_code == 422
    assert h.client.post("/api/decks/1/scenes/0/load", json={"track_id": tid + 1}).status_code == 404
    assert slot(h.conn, 1, 0) is None


def test_a_load_that_fails_leaves_a_playing_deck_alone_and_tells_the_clients(h, tmp_path, refs):
    good = add_track(h.conn, tmp_path, refs, hash_="good")
    gone = add_track(h.conn, tmp_path, refs, hash_="gone")
    shutil.rmtree(tmp_path / "stems" / "gone")
    load(h, 0, 0, good)
    assert h.client.post("/api/cells/0/0/fire").status_code == 200
    h.engine.pump(BLOCK)
    events: list[dict] = []
    h.ctx.subscribe(events.append)
    r = h.client.post("/api/decks/0/scenes/0/load", json={"track_id": gone, "phrase_index": 1})  # a reload of the playing cell, as the Left and Right keys send one
    assert r.status_code == 409 and r.json() == {"reason": "File not found: vocals.wav"}
    assert [(row["track_id"], row["phrase_index"], row["state"]) for row in h.client.get("/api/slots").json()] == [(good, 0, "ok")]  # the slot is as it was
    assert h.engine.registered == {(0, 0): (loops(tmp_path / "stems" / "good"), 8)}
    h.engine.pump(h.engine.bar)
    deck = h.state()["decks"][0]
    assert deck["playing_scenes"] == [0] and deck["meter"] > 0.1  # and the deck plays on
    assert {"type": "slots"} in events

    events.clear()
    r = h.client.post("/api/decks/1/scenes/0/load", json={"track_id": gone})  # onto an empty cell: that one is marked failed
    assert r.status_code == 409 and r.json() == {"reason": "File not found: vocals.wav"}
    assert {"type": "slots"} in events  # so the clients are told to look at the slots again
    assert [(row["deck"], row["track_id"], row["state"]) for row in h.client.get("/api/slots").json()] == [(0, good, "ok"), (1, gone, "failed")]


def test_a_pitch_that_cannot_be_made_is_refused_and_the_deck_plays_on(h, tmp_path, refs, monkeypatch):
    load(h, 0, 0, add_track(h.conn, tmp_path, refs))
    assert h.client.post("/api/cells/0/0/fire").status_code == 200
    h.engine.pump(BLOCK)
    was = dict(h.engine.registered)
    stand_in(monkeypatch, fail={"h1"})
    r = h.client.put("/api/decks/0/pitch", json={"semitones": 3, "scene": 0})
    assert r.status_code == 409 and r.json() == {"reason": "Could not stretch phrase-0-vocals.wav: simulated"}
    assert [(row["pitch"], row["state"]) for row in h.client.get("/api/slots").json()] == [(0, "ok")] and h.engine.registered == was  # the slot is as it was
    h.engine.pump(h.engine.bar)
    deck = h.state()["decks"][0]
    assert deck["playing_scenes"] == [0] and deck["meter"] > 0.1  # and the deck plays on, at the pitch it had


def test_pitch_and_clear_reach_the_engine(h, tmp_path, refs, monkeypatch):
    load(h, 0, 0, add_track(h.conn, tmp_path, refs))
    folder = tmp_path / "stems" / "h1"
    events: list[dict] = []
    h.ctx.subscribe(events.append)
    stand_in(monkeypatch)
    assert h.client.put("/api/decks/0/pitch", json={"semitones": 3, "scene": 0}).status_code == 200
    assert h.engine.registered[(0, 0)] == (loops(folder, pitch=3), 8) and slot(h.conn, 0, 0)["pitch"] == 3
    assert h.client.put("/api/decks/0/pitch", json={"semitones": 13, "scene": 0}).status_code == 422
    assert [row["pitch"] for row in h.client.get("/api/slots").json()] == [3]
    assert h.client.delete("/api/decks/0/scenes/0").status_code == 204
    assert h.engine.registered == {} and slot(h.conn, 0, 0) is None
    assert events.count({"type": "slots"}) == 2


def test_separation_done_replaces_pending_slot_keeping_phrase_bars_and_pitch(h, tmp_path, refs, monkeypatch):
    tid = add_track(h.conn, tmp_path, refs, stems=False)
    stand_in(monkeypatch)
    assert load(h, 2, 3, tid, phrase_index=1, bars=16)["pending_stems"] is True
    assert h.client.put("/api/decks/2/pitch", json={"semitones": 2, "scene": 3}).status_code == 200
    mix = tmp_path / ".fableton" / "h1"
    assert h.engine.registered[(2, 3)] == (loops(mix, pitch=2, phrase=1, bars=16, stems=("mix",)), 16)
    assert slot(h.conn, 2, 3)["stems_loaded"] == 1
    assert h.client.post("/api/cells/2/3/fire").json() == {"ok": True, "clips": 1}
    h.engine.pump(BLOCK)

    stems_dir = stems_arrive(h, tmp_path, refs, tid)
    events: list[dict] = []
    h.ctx.subscribe(events.append)
    h.ctx.on_job_event({"type": "job", "id": 99, "kind": "separate", "track_id": tid, "state": "done", "progress": 1, "error": None})
    row = slot(h.conn, 2, 3)
    assert (row["stems_loaded"], row["phrase_index"], row["bars"], row["pitch"], row["state"]) == (4, 1, 16, 2, "ok")
    assert h.engine.registered[(2, 3)] == (loops(stems_dir, pitch=2, phrase=1, bars=16), 16)
    assert {"type": "slots"} in events
    h.engine.pump(h.engine.bar)
    assert h.state()["decks"][2]["playing_scenes"] == [3] and h.state()["reason"] is None  # it played on, and changed to the stems on the bar line


def test_ingest_live_is_409_on_the_engine(h):
    r = h.client.post("/api/ingest/live")
    assert r.status_code == 409 and r.json() == {"reason": "Pulling files from a Live set needs the Live backend"}


# -- an engine that cannot be reached ------------------------------------------


def test_writes_409_when_the_engine_is_down(h, tmp_path, refs, monkeypatch):
    tid = add_track(h.conn, tmp_path, refs)
    load(h, 0, 0, tid)
    stand_in(monkeypatch)
    was = dict(h.engine.registered)
    h.engine.close()
    r = h.client.put("/api/crossfader", json={"value": 0.5})
    assert r.status_code == 409 and r.json() == {"reason": "The audio engine is closed"}
    writes = [
        ("POST", "/api/cells/0/0/fire", None),
        ("POST", "/api/cells/0/0/stop", None),
        ("POST", "/api/scenes/0/fire", None),
        ("PUT", "/api/decks/0/stems/1/mute", {"on": True}),
        ("PUT", "/api/decks/0/volume", {"value": 0.5}),
        ("PUT", "/api/decks/0/mute", {"on": True}),
        ("PUT", "/api/decks/0/solo", {"on": True}),
        ("PUT", "/api/quantize", {"value": 3}),
        ("PUT", "/api/tempo", {"bpm": 126}),
        ("POST", "/api/transport/start", None),
        ("POST", "/api/transport/stop", None),
        ("POST", "/api/transport/stop_all", None),
        ("POST", "/api/record/start", None),
        ("POST", "/api/record/stop", None),
        ("POST", "/api/decks/1/scenes/0/load", {"track_id": tid}),
        ("PUT", "/api/decks/0/pitch", {"semitones": 2, "scene": 0}),
        ("DELETE", "/api/decks/0/scenes/0", None),
    ]
    for method, url, body in writes:
        r = h.client.request(method, url, json=body)
        assert r.status_code == 409 and "engine" in r.json()["reason"], (method, url, r.text)
    rows = h.conn.execute("select * from engine_slots").fetchall()
    assert [(row["deck"], row["scene"], row["track_id"], row["pitch"], row["state"], row["stems_loaded"]) for row in rows] == [(0, 0, tid, 0, "ok", 4)]  # as it was
    assert h.engine.registered == was
    state = h.state()
    assert (state["tempo_target"], state["tempo"], state["quantize"]) == (128.0, 128.0, 4)  # the tempo that was asked for was not noted either
    assert wait_for(tempo_settled)  # and no re-stretch was left waiting for the engine


def test_reads_work_without_the_engine(h):
    h.engine.close()
    assert h.client.get("/api/tracks").status_code == 200
    assert h.client.get("/api/slots").status_code == 200
    assert h.client.get("/api/health").status_code == 200
    with h.client.websocket_connect("/ws") as ws:
        state = ws.receive_json()["state"]
    assert state["connected"] is False and state["reason"] == "The audio engine is closed" and state["backend"] == "engine"


# -- what a client is sent -----------------------------------------------------


def test_state_message_shape(h):
    with h.client.websocket_connect("/ws") as ws:
        first = ws.receive_json()
        assert ws.receive_json() == {"type": "slots"}
    assert first["type"] == "live" and first == h.backend.state_message()
    state = first["state"]
    live = {field.name for field in fields(LiveState)}
    assert live == {"connected", "template_ok", "reason", "tempo", "is_playing", "song_time", "quantize", "recording", "decks"}
    assert set(state) == live | ADDED  # every field Live sends, what the engine adds, and nothing else
    assert state["connected"] is True and state["template_ok"] is True and state["reason"] is None
    assert (state["tempo"], state["is_playing"], state["song_time"], state["quantize"], state["recording"]) == (128.0, False, 0.0, 4, False)
    assert state["backend"] == "engine"
    assert (state["tempo_target"], state["crossfader"], state["device"], state["last_recording"], state["underruns"]) == (128.0, 0.5, "null", None, 0)
    assert len(state["decks"]) == 8
    for deck in state["decks"]:
        assert set(deck) == {field.name for field in fields(DeckState)}
        assert deck == {"volume": 0.85, "muted": False, "soloed": False, "stems_muted": [False] * 4, "meter": 0.0, "playing_scenes": [], "fired_scenes": []}


def test_changes_and_meters_are_emitted_in_the_same_shape(h):
    events: list[dict] = []
    h.ctx.subscribe(events.append)
    assert h.client.put("/api/crossfader", json={"value": 0.25}).status_code == 200
    changes = [event for event in events if event["type"] == "live"]
    assert changes and changes[-1] == h.backend.state_message() and changes[-1]["state"]["crossfader"] == 0.25
    assert set(changes[-1]["state"]) == {field.name for field in fields(LiveState)} | ADDED
    h.engine.pump(BLOCK)
    assert events[-1] == {"type": "meters", "meters": [0.0] * 8, "song_time": 0.0, "is_playing": False, "tempo": 128.0}  # the frame Live's mirror sends


def test_health_reports_engine(h):
    assert h.client.get("/api/health").json() == {"ok": True, "backend": "engine"}


# -- the app's own start and stop ------------------------------------------------


def test_the_lifespan_starts_the_engine_backend_and_closes_it(tmp_path):
    engine = Engine(inprocess=True)
    settings = Settings(data_dir=tmp_path / "data", backend="engine", audio_device="null")
    before = set(threading.enumerate())
    # The job worker and the folder watch start as they do in the app. That is safe here: the database is new, so there is no job
    # to run and no folder to watch. (Without the worker the lifespan would not start the backend at all.)
    app = create_app(settings, engine=engine)
    with TestClient(app) as client:
        client.cookies.set("fb_token", ensure_token(settings.data_dir))
        assert client.get("/api/health").json() == {"ok": True, "backend": "engine"}
        with client.websocket_connect("/ws") as ws:
            first = ws.receive_json()
        assert first["type"] == "live" and first["state"]["backend"] == "engine" and first["state"]["connected"] is True
        assert client.put("/api/crossfader", json={"value": 0.3}).status_code == 200
        assert "fableton-engine-catch-up" in {thread.name for thread in threading.enumerate()}  # the backend was started, by the lifespan
    assert (engine.latest().connected, engine.latest().reason) == (False, "The audio engine is closed")  # and closed by it, the engine with it
    assert [thread.name for thread in set(threading.enumerate()) - before] == []  # with no thread left running
    conn = connect(settings.db_path)
    try:
        assert load_mixer_state(conn)["crossfader"] == 0.3  # the mix was saved on the way out
    finally:
        conn.close()
