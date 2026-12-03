"""Shared harness: app + fake Live + temp db for API tests."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from fableton.app import create_app
from fableton.auth import ensure_token
from fableton.config import Settings
from fableton.live.client import LiveClient
from fableton.live.layout import RESAMPLE_NAME, track_name
from tests.fakelive import FakeLive


def template_snapshot() -> dict:
    names = [track_name(d, s) for d in range(8) for s in range(4)] + [RESAMPLE_NAME]
    return {"status": "success", "result": {"track_count": len(names), "scene_count": 8, "return_tracks": [], "is_playing": False, "tempo": 128.0, "tracks": [{"index": i, "name": n, "type": "audio", "clips": 0, "muted": False, "soloed": False, "volume": 0.85} for i, n in enumerate(names)]}}


class Harness:
    def __init__(self, tmp_path: Path, template: bool = True):
        self.fake = FakeLive()
        snap = template_snapshot()
        if not template:
            snap["result"]["tracks"] = snap["result"]["tracks"][:3]
        self.fake.responses["get_session_snapshot"] = snap
        ok = {"status": "success", "result": {}}
        for t in ("fire_clip", "stop_clip", "fire_scene", "set_track_mute", "set_track_solo", "set_track_volume", "set_crossfader", "set_tempo", "start_playback", "stop_playback", "stop_all_clips", "trigger_session_record", "set_track_arm", "set_clip_trigger_quantization", "delete_clip", "set_clip_audio", "set_clip_loop", "set_clip_name", "set_clip_color"):
            self.fake.responses[t] = ok
        self.fake.responses["create_audio_clip"] = {"status": "success", "result": {"name": "x", "length": 128.0, "is_audio_clip": True}}
        self.fake.responses["get_session_info"] = {"status": "success", "result": {"tempo": 128.0, "is_playing": False, "current_song_time": 0.0, "clip_trigger_quantization": 4, "record_mode": False}}
        names = {t["index"]: t["name"] for t in snap["result"]["tracks"]}
        self.fake.responses["get_track_info"] = lambda p: {"status": "success", "result": {"index": p["track_index"], "name": names.get(p["track_index"], "?"), "mute": False, "solo": False, "volume": 0.85, "playing_slot_index": -1, "fired_slot_index": -1, "clip_slots": []}}
        self.fake.responses["get_track_meters"] = {"status": "success", "result": {"track": "x", "left": 0.0, "right": 0.0, "peak": 0.0}}
        self.settings = Settings(data_dir=tmp_path / "data", backend="live")
        self.live = LiveClient("127.0.0.1", self.fake.port)
        self.app = create_app(self.settings, live_client=self.live, start_worker=False)
        self.client = TestClient(self.app)
        self.client.cookies.set("fb_token", ensure_token(self.settings.data_dir))
        self.conn = self.app.state.ctx.conn

    def params(self, type_: str) -> list[dict]:
        out = []
        for c in self.fake.calls:
            if c["type"] == type_:
                out.append(c["params"])
            elif c["type"] == "batch":
                out += [s["params"] for s in c["params"]["commands"] if s["type"] == type_]
        return out

    def close(self):
        self.client.close()
        self.fake.close()
