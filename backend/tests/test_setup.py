import pytest

from fableton.live.client import LiveClient
from fableton.live.layout import RESAMPLE_NAME, track_name
from fableton.live.setup import CROSSFADE_A, CROSSFADE_B, SetNotEmpty, build_template
from tests.fakelive import FakeLive


def empty_snapshot(n_tracks: int = 2, scenes: int = 8, clips: int = 0) -> dict:
    result = {
        "track_count": n_tracks,
        "scene_count": scenes,
        "return_tracks": [],
        "tracks": [{"index": i, "name": f"{i + 1} Audio", "type": "audio", "clips": clips} for i in range(n_tracks)],
    }
    return {"status": "success", "result": result}


@pytest.fixture
def fake():
    f = FakeLive()
    f.responses["get_session_snapshot"] = empty_snapshot()
    for t in ("create_audio_track", "set_track_name", "create_scene", "create_return_track", "set_crossfade_assign", "set_track_routing"):
        f.responses[t] = {"status": "success", "result": {}}
    f.responses["get_arrangement_clips"] = {"status": "success", "result": {"clips": []}}
    yield f
    f.close()


def calls_of(fake: FakeLive, type_: str) -> list[dict]:
    out = []
    for c in fake.calls:
        if c["type"] == type_:
            out.append(c["params"])
        elif c["type"] == "batch":
            out += [s["params"] for s in c["params"]["commands"] if s["type"] == type_]
    return out


def test_build_template_refuses_set_with_clips(fake):
    fake.responses["get_session_snapshot"] = empty_snapshot(clips=1)
    client = LiveClient("127.0.0.1", fake.port)
    with pytest.raises(SetNotEmpty):
        build_template(client)
    assert calls_of(fake, "create_audio_track") == []


def test_build_template_issues_expected_commands(fake):
    client = LiveClient("127.0.0.1", fake.port)
    build_template(client)
    assert len(calls_of(fake, "create_audio_track")) == 33
    names = [p["name"] for p in calls_of(fake, "set_track_name")]
    assert names[:4] == ["D1 Vocals", "D1 Drums", "D1 Bass", "D1 Other"]
    assert names[-2:] == ["D8 Other", RESAMPLE_NAME]
    assert len(names) == 33
    # new tracks are appended after the 2 existing ones
    assert [p["track_index"] for p in calls_of(fake, "set_track_name")][:2] == [2, 3]
    assigns = calls_of(fake, "set_crossfade_assign")
    assert len(assigns) == 32
    assert all(a["assign"] == CROSSFADE_A for a in assigns[:16])
    assert all(a["assign"] == CROSSFADE_B for a in assigns[16:])
    assert len(calls_of(fake, "create_return_track")) == 2
    assert calls_of(fake, "create_scene") == []  # already 8 scenes


def test_build_template_pads_scenes_to_eight(fake):
    fake.responses["get_session_snapshot"] = empty_snapshot(scenes=5)
    client = LiveClient("127.0.0.1", fake.port)
    build_template(client)
    assert len(calls_of(fake, "create_scene")) == 3


def test_resample_track_routed_to_resampling(fake):
    client = LiveClient("127.0.0.1", fake.port)
    build_template(client)
    routing = calls_of(fake, "set_track_routing")
    assert routing and routing[-1]["track_index"] == 2 + 32
    assert "Resampling" in str(routing[-1])


def test_build_template_refuses_set_with_arrangement_clips(fake):
    fake.responses["get_arrangement_clips"] = lambda p: {"status": "success", "result": {"clips": [{"file_path": "/x.wav"}] if p["track_index"] == 1 else []}}
    client = LiveClient("127.0.0.1", fake.port)
    with pytest.raises(SetNotEmpty, match="arrangement"):
        build_template(client)
    assert calls_of(fake, "create_audio_track") == []


def test_build_template_refuses_when_template_names_already_exist(fake):
    snap = empty_snapshot()
    snap["result"]["tracks"].append({"index": 2, "name": "D1 Vocals", "type": "audio", "clips": 0})
    fake.responses["get_session_snapshot"] = snap
    fake.responses["get_arrangement_clips"] = {"status": "success", "result": {"clips": []}}
    client = LiveClient("127.0.0.1", fake.port)
    with pytest.raises(SetNotEmpty, match="already"):
        build_template(client)
