import pytest

from fableton.live.client import LiveClient, LiveDisconnected, LiveError, LiveTimeout
from tests.fakelive import FakeLive, default_responses


@pytest.fixture
def fake():
    f = FakeLive(default_responses())
    yield f
    f.close()


@pytest.fixture
def client(fake):
    c = LiveClient("127.0.0.1", fake.port)
    yield c
    c.close()


def test_send_returns_result(client, fake):
    result = client.send("get_session_snapshot")
    assert result["track_count"] == 12
    assert fake.calls[-1] == {"type": "get_session_snapshot", "params": {}}


def test_send_passes_params(client, fake):
    client.send("get_track_info", {"track_index": 0})
    assert fake.calls[-1]["params"] == {"track_index": 0}


def test_error_status_raises_live_error_with_message(client, fake):
    fake.responses["fire_clip"] = {"status": "error", "message": "Clip slot is empty"}
    with pytest.raises(LiveError, match="Clip slot is empty"):
        client.send("fire_clip", {"track_index": 0, "clip_index": 0})


def test_timeout_raises_live_timeout(client, fake):
    fake.silent_types.add("get_session_info")
    with pytest.raises(LiveTimeout):
        client.send("get_session_info", timeout=0.2)


def test_reply_split_across_two_packets_is_reassembled(client, fake):
    fake.split_replies = True
    assert client.send("get_session_snapshot")["track_count"] == 12


def test_malformed_reply_raises_live_error(client, fake):
    fake.junk_for.add("get_session_info")
    with pytest.raises(LiveError):
        client.send("get_session_info", timeout=0.5)


def test_reconnects_once_after_server_restart(client, fake):
    client.send("get_session_snapshot")
    fake.drop_clients()
    assert client.send("get_session_snapshot")["track_count"] == 12


def test_disconnected_when_server_gone(fake):
    c = LiveClient("127.0.0.1", fake.port)
    c.send("get_session_snapshot")
    fake.close()
    with pytest.raises(LiveDisconnected):
        c.send("get_session_snapshot", timeout=0.5)
    assert c.connected is False


def test_batch_sends_type_batch(client, fake):
    results = client.batch([("get_session_info", {}), ("get_track_meters", {"track_index": 0})])
    assert fake.calls[-1]["type"] == "batch"
    assert [c["type"] for c in fake.calls[-1]["params"]["commands"]] == ["get_session_info", "get_track_meters"]
    assert len(results) == 2
    assert results[1]["track"]


def test_connected_false_before_first_send(fake):
    c = LiveClient("127.0.0.1", fake.port)
    assert c.connected is False
    c.send("get_session_info")
    assert c.connected is True
    c.close()


def test_batch_error_reports_failing_step(client, fake):
    fake.responses["fire_clip"] = lambda p: (
        {"status": "error", "message": "Clip slot is empty"} if p["clip_index"] == 1 else {"status": "success", "result": {"ok": p["clip_index"]}}
    )
    from fableton.live.client import LiveBatchError

    with pytest.raises(LiveBatchError) as exc:
        client.batch([("fire_clip", {"track_index": 0, "clip_index": 0}), ("fire_clip", {"track_index": 0, "clip_index": 1}), ("fire_clip", {"track_index": 0, "clip_index": 2})])
    assert exc.value.index == 1
    assert exc.value.completed == 1
    assert "Clip slot is empty" in str(exc.value)
