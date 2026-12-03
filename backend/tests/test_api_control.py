import pytest

from tests.apiharness import Harness


@pytest.fixture
def h(tmp_path):
    harness = Harness(tmp_path)
    yield harness
    harness.close()


def test_fire_cell_batches_four_fire_clip_calls(h, tmp_path):
    tid = _load(h, tmp_path, "Full1", stems=True)
    assert h.client.post("/api/decks/2/scenes/1/load", json={"track_id": tid}).status_code == 200
    h.fake.calls.clear()
    r = h.client.post("/api/cells/2/1/fire")
    assert r.status_code == 200, r.text
    fires = h.params("fire_clip")
    assert [(p["track_index"], p["clip_index"]) for p in fires] == [(8, 1), (9, 1), (10, 1), (11, 1)]
    assert [c["type"] for c in h.fake.calls if c["type"] in ("fire_clip", "batch")] == ["batch"]


def test_stop_cell_and_scene_fire(h, tmp_path):
    tid = _load(h, tmp_path, "Full2", stems=True)
    h.client.post("/api/decks/0/scenes/0/load", json={"track_id": tid})
    h.fake.calls.clear()
    assert h.client.post("/api/cells/0/0/stop").status_code == 200
    assert len(h.params("stop_clip")) == 4
    assert h.client.post("/api/scenes/3/fire").status_code == 200
    assert h.params("fire_scene") == [{"scene_index": 3}]


def test_stem_mute_hits_single_track(h):
    r = h.client.put("/api/decks/1/stems/2/mute", json={"on": True})
    assert r.status_code == 200
    assert h.params("set_track_mute") == [{"track_index": 6, "mute": True}]


def test_deck_volume_sets_all_four_tracks(h):
    r = h.client.put("/api/decks/0/volume", json={"value": 0.5})
    assert r.status_code == 200
    assert h.params("set_track_volume") == [{"track_index": i, "volume": 0.5} for i in range(4)]


def test_deck_mute_and_solo(h):
    assert h.client.put("/api/decks/7/mute", json={"on": True}).status_code == 200
    assert [p["track_index"] for p in h.params("set_track_mute")] == [28, 29, 30, 31]
    assert h.client.put("/api/decks/7/solo", json={"on": False}).status_code == 200
    assert all(p["solo"] is False for p in h.params("set_track_solo"))


def test_crossfader_tempo_transport_record(h):
    assert h.client.put("/api/crossfader", json={"value": 0.25}).status_code == 200
    assert h.params("set_crossfader") == [{"value": 0.25}]
    assert h.client.put("/api/tempo", json={"bpm": 126.5}).status_code == 200
    assert h.params("set_tempo") == [{"tempo": 126.5}]
    for action, cmd in (("start", "start_playback"), ("stop", "stop_playback"), ("stop_all", "stop_all_clips")):
        assert h.client.post(f"/api/transport/{action}").status_code == 200
        assert h.params(cmd)
    assert h.client.post("/api/record/start").status_code == 200
    assert h.params("set_track_arm") == [{"track_index": 32, "arm": True}]
    assert h.params("trigger_session_record")
    assert h.client.post("/api/record/stop").status_code == 200
    assert h.params("set_track_arm")[-1] == {"track_index": 32, "arm": False}


def test_crossfader_range_validated(h):
    assert h.client.put("/api/crossfader", json={"value": 1.5}).status_code == 422
    assert h.client.put("/api/tempo", json={"bpm": 10}).status_code == 422
    assert h.client.put("/api/decks/0/volume", json={"value": -0.1}).status_code == 422
    assert h.params("set_crossfader") == []


def test_index_out_of_range_422(h):
    assert h.client.post("/api/cells/8/0/fire").status_code == 422
    assert h.client.post("/api/cells/0/8/fire").status_code == 422
    assert h.client.put("/api/decks/0/stems/4/mute", json={"on": True}).status_code == 422
    assert h.client.post("/api/scenes/9/fire").status_code == 422


def test_writes_409_when_template_missing(tmp_path):
    h = Harness(tmp_path, template=False)
    try:
        r = h.client.post("/api/cells/0/0/fire")
        assert r.status_code == 409
        assert "template" in r.json()["reason"].lower()
        assert h.params("fire_clip") == []
    finally:
        h.close()


def test_writes_409_when_live_disconnected(h):
    h.fake.close()
    r = h.client.post("/api/cells/0/0/fire")
    assert r.status_code == 409
    assert "live" in r.json()["reason"].lower()


def test_reads_work_without_live(h):
    h.fake.close()
    assert h.client.get("/api/tracks").status_code == 200
    assert h.client.get("/api/health").status_code == 200


def _load(h, tmp_path, title, stems):
    from tests.test_decks import add_track

    return add_track(h.conn, tmp_path, title=title, hash_=title.lower(), stems=stems)


def test_fire_pending_slot_fires_only_loaded_stems(h, tmp_path):
    tid = _load(h, tmp_path, "Pend", stems=False)
    assert h.client.post("/api/decks/1/scenes/0/load", json={"track_id": tid}).status_code == 200
    h.fake.calls.clear()
    assert h.client.post("/api/cells/1/0/fire").status_code == 200
    assert [p["track_index"] for p in h.params("fire_clip")] == [4]


def test_fire_empty_slot_is_a_noop_and_failed_slot_is_409(h, tmp_path):
    assert h.client.post("/api/cells/5/5/fire").status_code == 200
    assert h.params("fire_clip") == []
    tid = _load(h, tmp_path, "Full", stems=True)
    h.client.post("/api/decks/0/scenes/0/load", json={"track_id": tid})
    h.conn.execute("update slots set state = 'failed'")
    r = h.client.post("/api/cells/0/0/fire")
    assert r.status_code == 409 and "reload" in r.json()["reason"].lower()


def test_separation_done_replaces_pending_slot_with_four_stems(h, tmp_path):
    from pathlib import Path

    from tests.test_decks import wav

    tid = _load(h, tmp_path, "Pend2", stems=False)
    h.client.post("/api/decks/2/scenes/3/load", json={"track_id": tid})
    assert h.conn.execute("select stems_loaded from slots").fetchone()["stems_loaded"] == 1
    stems_dir = Path(h.conn.execute("select stems_dir from tracks where id = ?", (tid,)).fetchone()["stems_dir"] or tmp_path / "stems" / "pend2")
    for n in ("vocals", "drums", "bass", "other"):
        wav(stems_dir / f"{n}.wav")
    h.conn.execute("update tracks set stems_state = 'ready', stems_dir = ? where id = ?", (str(stems_dir), tid))
    h.fake.calls.clear()
    h.app.state.ctx.on_job_event({"type": "job", "id": 99, "kind": "separate", "track_id": tid, "state": "done", "progress": 1, "error": None})
    assert h.conn.execute("select stems_loaded from slots").fetchone()["stems_loaded"] == 4
    assert [Path(p["path"]).name for p in h.params("create_audio_clip")] == ["phrase-0-vocals.wav", "phrase-0-drums.wav", "phrase-0-bass.wav", "phrase-0-other.wav"]
