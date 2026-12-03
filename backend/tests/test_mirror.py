import pytest

from fableton.live.client import LiveClient
from fableton.live.mirror import DeckState, LiveState, Mirror, state_to_json
from fableton.live.session import LiveSession
from tests.apiharness import Harness, template_snapshot
from tests.fakelive import FakeLive


class FakeSet:
    """Fake Live whose track infos and meters are driven by a tiny model."""

    def __init__(self):
        self.fake = FakeLive()
        self.playing: dict[int, int] = {}  # track_index -> playing slot
        self.fired: dict[int, int] = {}
        self.tempo = 128.0
        self.is_playing = True
        self.song_time = 7.5
        self.muted: set[int] = set()
        self.fake.responses["get_session_snapshot"] = template_snapshot()
        self.fake.responses["get_session_info"] = lambda p: {"status": "success", "result": {"tempo": self.tempo, "is_playing": self.is_playing, "current_song_time": self.song_time, "clip_trigger_quantization": 4, "record_mode": False}}
        names = {t["index"]: t["name"] for t in template_snapshot()["result"]["tracks"]}
        self.fake.responses["get_track_info"] = lambda p: {"status": "success", "result": {"index": p["track_index"], "name": names.get(p["track_index"], "?"), "mute": p["track_index"] in self.muted, "solo": False, "volume": 0.85, "playing_slot_index": self.playing.get(p["track_index"], -1), "fired_slot_index": self.fired.get(p["track_index"], -1)}}
        self.fake.responses["get_track_meters"] = lambda p: {"status": "success", "result": {"track": "x", "left": 0.5, "right": 0.4, "peak": 0.6}}
        self.client = LiveClient("127.0.0.1", self.fake.port)
        self.session = LiveSession(self.client)

    def close(self):
        self.client.close()
        self.fake.close()


@pytest.fixture
def fs():
    s = FakeSet()
    yield s
    s.close()


def test_state_built_from_snapshot_and_track_infos(fs):
    fs.playing[4] = 2
    fs.playing[5] = 2
    fs.muted.add(5)
    m = Mirror(fs.session)
    state = m.poll_once()
    assert isinstance(state, LiveState)
    assert state.connected and state.template_ok and state.reason is None
    assert state.tempo == 128.0 and state.is_playing is True and state.song_time == 7.5
    assert state.quantize == 4
    assert len(state.decks) == 8
    d1: DeckState = state.decks[1]
    assert d1.playing_scenes == [2] and d1.stems_muted == [False, True, False, False]
    assert d1.meter == pytest.approx(0.6)
    assert state.decks[0].playing_scenes == []
    assert len([c for c in fs.fake.calls if c["type"] == "batch"]) == 1  # one round trip


def test_unchanged_state_not_re_emitted(fs):
    emitted = []
    m = Mirror(fs.session, on_change=emitted.append)
    m.tick()
    m.tick()
    assert len(emitted) == 1
    fs.song_time = 9.0  # song position changes every poll; it alone must not spam
    m.tick()
    assert len(emitted) == 1
    assert m.latest().song_time == 9.0


def test_launch_in_live_shows_playing_scene_next_poll(fs):
    emitted = []
    m = Mirror(fs.session, on_change=emitted.append)
    m.tick()
    fs.fired[8] = 3
    m.tick()
    assert emitted[-1].decks[2].fired_scenes == [3]
    fs.fired.pop(8)
    for i in range(8, 12):
        fs.playing[i] = 3
    m.tick()
    assert emitted[-1].decks[2].playing_scenes == [3] and emitted[-1].decks[2].fired_scenes == []
    assert len(emitted) == 3


def test_disconnect_sets_connected_false_and_reason(fs):
    emitted = []
    m = Mirror(fs.session, on_change=emitted.append)
    m.tick()
    fs.fake.close()
    m.tick()
    assert emitted[-1].connected is False
    assert "live" in emitted[-1].reason.lower()
    assert emitted[-1].decks == emitted[0].decks  # last known decks kept for display


def test_reconnect_resumes_and_resolves_layout_again(fs):
    emitted = []
    m = Mirror(fs.session, on_change=emitted.append)
    m.tick()
    fs.fake.drop_clients()
    fs.session.invalidate()
    m.tick()
    assert emitted[-1].connected is True and emitted[-1].template_ok is True
    assert fs.session.layout is not None


def test_template_missing_reports_reason(tmp_path):
    fake = FakeLive()
    snap = template_snapshot()
    snap["result"]["tracks"] = snap["result"]["tracks"][:5]
    fake.responses["get_session_snapshot"] = snap
    fake.responses["get_session_info"] = {"status": "success", "result": {"tempo": 120.0, "is_playing": False, "current_song_time": 0.0}}
    client = LiveClient("127.0.0.1", fake.port)
    try:
        m = Mirror(LiveSession(client))
        state = m.poll_once()
        assert state.connected is True and state.template_ok is False
        assert "template" in state.reason.lower()
        assert state.tempo == 120.0
    finally:
        client.close()
        fake.close()


def test_state_to_json_is_plain(fs):
    state = Mirror(fs.session).poll_once()
    j = state_to_json(state)
    assert j["type"] == "live" and j["state"]["decks"][0]["stems_muted"] == [False] * 4


def test_ws_sends_full_state_on_connect(tmp_path):
    h = Harness(tmp_path)
    try:
        with h.client.websocket_connect("/ws") as ws:
            first = ws.receive_json()
            assert first["type"] == "live"
            assert first["state"]["template_ok"] is True
            second = ws.receive_json()
            assert second["type"] == "slots"
            h.app.state.ctx.emit({"type": "job", "id": 1, "kind": "analyze", "state": "done", "progress": 1, "error": None, "track_id": 1})
            third = ws.receive_json()
            assert third["type"] == "job" and third["id"] == 1
    finally:
        h.close()


def test_ws_without_token_is_rejected(tmp_path):
    h = Harness(tmp_path)
    try:
        h.client.cookies.clear()
        with pytest.raises(Exception):
            with h.client.websocket_connect("/ws"):
                pass
    finally:
        h.close()


def test_renamed_or_reordered_tracks_invalidate_layout(fs):
    """Critical review finding: a set swap or reorder must stop writes, not hit arbitrary tracks."""
    m = Mirror(fs.session)
    assert m.poll_once().template_ok is True
    # Live now answers get_track_info with different names at the cached indices
    fs.fake.responses["get_track_info"] = lambda p: {"status": "success", "result": {"index": p["track_index"], "name": "Other Project Track", "mute": False, "solo": False, "volume": 0.85, "playing_slot_index": -1, "fired_slot_index": -1}}
    state = m.poll_once()
    assert state.template_ok is False
    assert "template" in (state.reason or "").lower()
    assert fs.session.layout is None


def test_reconnect_forces_layout_re_resolve(fs):
    from fableton.live.session import LiveUnavailable

    fs.session.require_layout()
    first = fs.session.layout
    fs.fake.drop_clients()
    fs.fake.responses["get_session_snapshot"] = {"status": "success", "result": {"track_count": 2, "scene_count": 8, "return_tracks": [], "tracks": [{"index": 0, "name": "A", "type": "audio", "clips": 0}, {"index": 1, "name": "B", "type": "audio", "clips": 0}]}}
    fs.client.send("get_session_info")  # transparent reconnect happens here
    assert fs.client.reconnects == 1
    with pytest.raises(LiveUnavailable):
        fs.session.require_layout()
    assert fs.session.layout is None and first is not None


def test_recording_comes_from_resample_track_clips(fs):
    m = Mirror(fs.session)
    assert m.poll_once().recording is False
    resample = fs.session.layout.resample
    base = fs.fake.responses["get_track_info"]

    def info(p):
        r = base(p)
        if p["track_index"] == resample:
            r["result"]["clip_slots"] = [{"index": 0, "has_clip": True, "clip": {"name": "x", "length": 8, "is_playing": True, "is_recording": True}}]
        return r

    fs.fake.responses["get_track_info"] = info
    assert m.poll_once().recording is True


def test_meters_frame_emitted_every_tick_without_full_state(fs):
    frames = []
    m = Mirror(fs.session, on_change=lambda s: frames.append(("live", s)), on_meters=lambda f: frames.append(("meters", f)))
    m.tick()
    m.tick()
    kinds = [k for k, _ in frames]
    assert kinds == ["live", "meters", "meters"]
    meters = frames[-1][1]
    assert meters["type"] == "meters" and len(meters["meters"]) == 8 and meters["meters"][0] == pytest.approx(0.6)
    assert "song_time" in meters
