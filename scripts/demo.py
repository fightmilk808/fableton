"""Run Fableton with invented tracks and a stand-in for Ableton Live.

    cd backend && uv run python ../scripts/demo.py        # then open the link it prints

Nothing here needs Ableton, Demucs or any music. The library holds a handful of made-up
tracks (short synthesized tones), a few decks are already loaded and playing, and a small
socket server answers the same commands Live's remote script does, so every control in the
grid works. Use it to look around, to take screenshots, or to check an install.

The demo keeps its own data folder (`demo-data/`, ignored by git) and its own port, so it
never touches a real library or a real Live set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import socket
import threading
import time
import wave
from pathlib import Path

import numpy as np
import uvicorn

from fableton.app import create_app
from fableton.auth import ensure_token
from fableton.config import Settings
from fableton.db import connect, migrate
from fableton.library.analysis import PEAK_BUCKETS
from fableton.library.separate import STEM_FILES
from fableton.live.layout import DECKS, STEMS, expected_names

ROOT = Path(__file__).resolve().parents[1]
SCENES = 8
TEMPO = 140.0
SR = 22050
SECONDS = 64

# (artist, title, bpm, key, camelot, stems_state)
TRACKS = [
    ("Low Orbit", "Glass Harbor", 140.0, "D# minor", "2A", "ready"),
    ("Mirelle Vance", "Paper Lanterns", 140.0, "F# minor", "11A", "ready"),
    ("Kestrel & Wren", "Night Bus North", 110.0, "A minor", "8A", "ready"),
    ("Tamsin Road", "Salt Flats", 92.0, "E minor", "9A", "ready"),
    ("Odd Meridian", "Copper Wire", 156.0, "C# major", "3B", "ready"),
    ("Halden", "Slow Weather", 128.0, "G major", "9B", "ready"),
    ("Juniper Static", "Tin Roof", 140.0, "C minor", "5A", "running"),
    ("Pale Engine", "Second Floor", 100.0, "B minor", "10A", "none"),
]

# (deck, scene, track number, playing)
LOADED = [(0, 0, 1, True), (1, 0, 2, True), (2, 1, 5, True), (4, 2, 3, True), (0, 1, 6, False), (1, 2, 4, False), (3, 0, 4, False), (5, 3, 1, False)]


def tone(seed: int, bpm: float) -> np.ndarray:
    """A minute of sine, sub and a click on each beat: enough for a waveform and a slice."""
    rng = np.random.default_rng(seed)
    t = np.arange(SR * SECONDS) / SR
    root = 55.0 * 2 ** (rng.integers(0, 12) / 12)
    beat = (t * bpm / 60.0) % 1.0
    kick = np.sin(2 * np.pi * 50 * t) * np.exp(-beat * 9)
    pad = 0.3 * np.sin(2 * np.pi * root * 2 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * t / 8))
    bars = (t * bpm / 240.0).astype(int)
    shape = np.where((bars // 8) % 4 == 3, 0.35, 1.0)  # a quiet eight bars in every thirty-two
    return np.clip((0.6 * kick + pad) * shape, -1, 1).astype(np.float32)


def write_wav(path: Path, samples: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((samples * 32767).astype(np.int16).tobytes())


def peaks(samples: np.ndarray) -> bytes:
    size = int(np.ceil(samples.size / PEAK_BUCKETS))
    padded = np.zeros(size * PEAK_BUCKETS, dtype=np.float32)
    padded[: samples.size] = np.abs(samples)
    return padded.reshape(PEAK_BUCKETS, size).max(axis=1).astype(np.float32).tobytes()


def seed(data: Path) -> None:
    """Build the demo library from nothing. Safe to run again: it starts over each time."""
    if data.exists():
        shutil.rmtree(data)
    for sub in ("audio", "stems", "peaks"):
        (data / sub).mkdir(parents=True)
    conn = connect(data / "fableton.db")
    migrate(conn)
    for n, (artist, title, bpm, key, camelot, stems_state) in enumerate(TRACKS, 1):
        samples = tone(n, bpm)
        src = data / "audio" / f"{artist} - {title}.wav"
        write_wav(src, samples)
        digest = hashlib.sha1(src.read_bytes()).hexdigest()
        peaks_path = data / "peaks" / f"{digest}.f32"
        peaks_path.write_bytes(peaks(samples))
        stems_dir = None
        if stems_state == "ready":
            stems_dir = data / "stems" / digest
            stems_dir.mkdir()
            for name in STEM_FILES:  # four links to the one file: the demo has no separator
                (stems_dir / name).symlink_to(src)
        phrase = 32 * 60.0 / bpm
        phrases = [round(i * phrase, 4) for i in range(int(SECONDS // phrase))]
        conn.execute(
            """insert into tracks (content_hash, path, title, artist, duration_s, bpm, key_name, camelot,
                   first_downbeat_s, beat_grid, phrase_s, peaks_path, stems_dir, stems_state, analysis_state, source)
               values (?, ?, ?, ?, ?, ?, ?, ?, 0.0, ?, ?, ?, ?, ?, 'ready', 'folder')""",
            (digest, str(src), title, artist, float(SECONDS), bpm, key, camelot, json.dumps({"candidates": [bpm / 2, bpm, bpm * 2]}),
             json.dumps(phrases), str(peaks_path), str(stems_dir) if stems_dir else None, stems_state),
        )
    for deck, scene, track, _ in LOADED:
        conn.execute("insert into slots (deck, scene, track_id, phrase_index, stems_loaded) values (?, ?, ?, 1, 4)", (deck, scene, track))
    conn.commit()
    conn.close()


class StandInLive:
    """Answers Live's remote-script protocol from memory: one JSON object in, one out."""

    def __init__(self) -> None:
        names = expected_names()
        self.tracks = [{"name": n, "volume": 0.85, "mute": False, "solo": False, "clips": set(), "playing": -1, "fired": -1} for n in names]
        self.tempo, self.playing, self.quantize, self.started = TEMPO, True, 4, time.monotonic()
        for deck, scene, _, playing in LOADED:
            for s in range(len(STEMS)):
                tr = self.tracks[deck * len(STEMS) + s]
                tr["clips"].add(scene)
                if playing:
                    tr["playing"] = scene
        self.tracks[3]["mute"] = True          # deck 1 with its "Other" stem pulled, as in a real set
        for i in range(4, 8):
            self.tracks[i]["volume"] = 0.72
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(("127.0.0.1", 0))
        self._srv.listen(5)
        self.port = self._srv.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def _beats(self) -> float:
        return (time.monotonic() - self.started) * self.tempo / 60.0 if self.playing else 0.0

    def _track(self, p: dict) -> dict:
        return self.tracks[int(p.get("track_index", 0))]

    def _info(self, i: int) -> dict:
        tr = self.tracks[i]
        slots = [{"index": s, "has_clip": s in tr["clips"], "clip": {"name": tr["name"], "is_recording": False} if s in tr["clips"] else None} for s in range(SCENES)]
        return {"index": i, "name": tr["name"], "volume": tr["volume"], "mute": tr["mute"], "solo": tr["solo"], "panning": 0.0, "arm": False,
                "is_audio_track": True, "is_midi_track": False, "playing_slot_index": tr["playing"] if self.playing else -1, "fired_slot_index": tr["fired"],
                "clip_slots": slots, "devices": []}

    def _meter(self, i: int) -> dict:
        deck = self.tracks[i : i + len(STEMS)]
        live = self.playing and any(t["playing"] >= 0 and not t["mute"] for t in deck)
        beat = self._beats() % 1.0
        peak = (0.45 + 0.4 * math.exp(-beat * 5)) * deck[0]["volume"] / 0.85 if live else 0.0
        return {"track": self.tracks[i]["name"], "peak": peak, "left": peak, "right": peak * 0.96}

    def reply(self, kind: str, p: dict):
        if kind == "get_session_snapshot":
            tracks = [{"index": i, "id": i + 1, "name": t["name"], "type": "audio", "volume": t["volume"], "muted": t["mute"], "soloed": t["solo"], "armed": False,
                       "clips": len(t["clips"]), "devices": []} for i, t in enumerate(self.tracks)]
            return {"tracks": tracks, "track_count": len(tracks), "scene_count": SCENES, "tempo": self.tempo, "is_playing": self.playing,
                    "time_signature": "4/4", "return_tracks": ["A-Reverb", "B-Delay"]}
        if kind == "get_session_info":
            return {"tempo": self.tempo, "is_playing": self.playing, "current_song_time": self._beats(), "clip_trigger_quantization": self.quantize,
                    "record_mode": False, "scene_count": SCENES, "return_track_count": 2, "live_version": "demo", "bridge_version": "demo"}
        if kind == "get_track_info":
            return self._info(int(p.get("track_index", 0)))
        if kind == "get_track_meters":
            return self._meter(int(p.get("track_index", 0)))
        if kind == "set_track_mute":
            self._track(p)["mute"] = bool(p.get("mute"))
        elif kind == "set_track_solo":
            self._track(p)["solo"] = bool(p.get("solo"))
        elif kind == "set_track_volume":
            self._track(p)["volume"] = float(p.get("volume", 0.85))
        elif kind == "set_tempo":
            self.tempo = float(p.get("tempo", self.tempo))
        elif kind == "set_clip_trigger_quantization":
            self.quantize = int(p.get("value", self.quantize))
        elif kind == "create_audio_clip":
            self._track(p)["clips"].add(int(p.get("clip_index", 0)))
        elif kind == "delete_clip":
            tr, scene = self._track(p), int(p.get("clip_index", 0))
            tr["clips"].discard(scene)
            if tr["playing"] == scene:
                tr["playing"] = -1
        elif kind == "fire_clip":
            tr, scene = self._track(p), int(p.get("clip_index", 0))
            if scene in tr["clips"]:
                tr["playing"] = scene
                self.playing = True
        elif kind == "stop_clip":
            self._track(p)["playing"] = -1
        elif kind == "fire_scene":
            scene = int(p.get("scene_index", 0))
            for tr in self.tracks:
                tr["playing"] = scene if scene in tr["clips"] else -1
            self.playing = True
        elif kind == "stop_all_clips":
            for tr in self.tracks:
                tr["playing"] = -1
        elif kind == "start_playback":
            self.playing, self.started = True, time.monotonic()
        elif kind == "stop_playback":
            self.playing = False
        return {}

    def _answer(self, command: dict) -> dict:
        kind, params = command.get("type", ""), command.get("params") or {}
        if kind == "batch":
            subs = params.get("commands", [])
            results = [{"type": s.get("type"), "result": self.reply(s.get("type", ""), s.get("params") or {})} for s in subs]
            return {"status": "success", "result": {"executed": len(results), "results": results}}
        return {"status": "success", "result": self.reply(kind, params)}

    def _accept(self) -> None:
        while True:
            client, _ = self._srv.accept()
            threading.Thread(target=self._serve, args=(client,), daemon=True).start()

    def _serve(self, client: socket.socket) -> None:
        buf = b""
        while True:
            try:
                chunk = client.recv(65536)
            except OSError:
                return
            if not chunk:
                return
            buf += chunk
            try:
                command = json.loads(buf.decode())
            except json.JSONDecodeError:
                continue
            buf = b""
            client.sendall(json.dumps(self._answer(command)).encode())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--data", default=str(ROOT / "demo-data"))
    args = ap.parse_args()

    data = Path(args.data)
    seed(data)
    live = StandInLive()
    dist = ROOT / "frontend" / "dist"
    if not dist.is_dir():
        raise SystemExit("Build the front end first: cd frontend && npm ci && npm run build")
    settings = Settings(data_dir=data, port=args.port, live_port=live.port, frontend_dist=dist, backend="live")
    token = ensure_token(data)
    print(f"\nFableton demo:  http://localhost:{args.port}/?t={token}\n", flush=True)
    uvicorn.run(create_app(settings), host="127.0.0.1", port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
