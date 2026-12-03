"""Play a compiled plan through the HTTP API on Live's 8-bar launch grid.

Loads are done ahead of time onto spare rows; launches go out during the window before
they are due and Live's launch quantization lands them on the bar line. The song position
comes from the websocket and is extrapolated between frames.
"""

from __future__ import annotations

import asyncio
import json
import math
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from fableton.sets.plan import PHRASE, compile_plan, describe

CLOCK_LATENCY = 0.25  # seconds a websocket frame is old when it arrives, roughly
STALL_SECONDS = 6.0


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


class Api:
    """Thin client for the control endpoints; in dry mode it only sleeps."""

    def __init__(self, base: str, token: str, dry: bool = False, speed: float = 30.0, load_cost: float = 4.0, live=None):
        self.base, self.token, self.dry, self.speed, self.load_cost = base.rstrip("/"), token, dry, speed, load_cost
        self.live = live  # a LiveClient for what the HTTP API does not cover: raw clips, arrangement record
        self._vocals: dict[int, int] = {}

    def bus_track(self, deck: int) -> int | None:
        if not hasattr(self, "_buses"):
            snap = self.live.send("get_session_snapshot")
            self._buses = {d: next((t["index"] for t in snap["tracks"] if t["name"] == f"D{d + 1} Bus"), None) for d in range(8)}
        return self._buses[deck]

    def macro(self, deck: int, name: str, value: float) -> bool:
        """Set a macro on the deck bus's rack (device 0). No bus or no rack: skipped."""
        if self.dry:
            return True
        bus = self.bus_track(deck)
        if bus is None:
            return False
        try:
            self.live.send("set_device_parameter", {"track_index": bus, "device_index": 0, "parameter": name, "value": value})
            return True
        except Exception as e:  # noqa: BLE001
            log(f"   !! macro {name} on deck {deck + 1}: {e}")
            return False

    def vocals_track(self, deck: int) -> int:
        if not self._vocals:
            snap = self.live.send("get_session_snapshot")
            self._vocals = {d: next(t["index"] for t in snap["tracks"] if t["name"] == f"D{d + 1} Vocals") for d in range(8)}
        return self._vocals[deck]

    def raw_load(self, deck: int, row: int, path: str, name: str) -> bool:
        """Put an unwarped audio file on the deck's Vocals track at `row`."""
        if self.dry:
            time.sleep(1.0 / self.speed)
            return True
        track = self.vocals_track(deck)
        try:
            self.live.send("delete_clip", {"track_index": track, "clip_index": row})
        except Exception:  # noqa: BLE001 - empty slot
            pass
        try:
            self.live.send("create_audio_clip", {"track_index": track, "clip_index": row, "path": path}, timeout=60.0)
            self.live.send("set_clip_audio", {"track_index": track, "clip_index": row, "warping": False})
            self.live.send("set_clip_name", {"track_index": track, "clip_index": row, "name": name[:60]})
            self.live.send("set_clip_loop", {"track_index": track, "clip_index": row, "looping": False})
        except Exception as e:  # noqa: BLE001
            log(f"   !! raw load {name}: {e}")
            return False
        return True

    def raw(self, kind: str, deck: int, row: int) -> bool:
        if self.dry:
            return True
        try:
            self.live.send(kind, {"track_index": self.vocals_track(deck), "clip_index": row})
            return True
        except Exception as e:  # noqa: BLE001
            log(f"   !! {kind} raw deck {deck + 1} row {row + 1}: {e}")
            return False

    def arrange(self, on: bool) -> None:
        if self.dry or self.live is None:
            return
        try:
            self.live.send("set_record_mode", {"enabled": on})
        except Exception as e:  # noqa: BLE001
            log(f"   !! arrangement record {on}: {e}")

    def call(self, method: str, path: str, body: dict | None = None, timeout: float = 90.0, cost: float = 0.5):
        if self.dry:
            time.sleep(cost / self.speed)
            return 200, {}
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(f"{self.base}/api{path}?t={self.token}", method=method, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
                return r.status, (json.loads(raw) if raw else {})
        except urllib.error.HTTPError as e:
            return e.code, {"error": e.read().decode(errors="replace")[:200]}
        except Exception as e:  # noqa: BLE001 - keep the set going
            return 0, {"error": str(e)}

    def do(self, act: tuple) -> bool:
        kind = act[0]
        if kind == "fire":
            code, res = self.call("POST", f"/cells/{act[1]}/{act[2]}/fire")
            ok = code == 200 and (self.dry or res.get("clips", 0) > 0)
        elif kind == "stop":
            code, res = self.call("POST", f"/cells/{act[1]}/{act[2]}/stop")
            ok = code == 200
        elif kind == "stem":
            code, res = self.call("PUT", f"/decks/{act[1]}/stems/{act[2]}/mute", {"on": act[3]})
            ok = code == 200
        elif kind == "vol":
            code, res = self.call("PUT", f"/decks/{act[1]}/volume", {"value": act[2]})
            ok = code == 200
        elif kind == "tempo":
            code, res = self.call("PUT", "/tempo", {"bpm": act[1]})
            ok = code == 200
        elif kind == "xf":
            code, res = self.call("PUT", "/crossfader", {"value": act[1]})
            ok = code == 200
        elif kind == "quantize":
            code, res = self.call("PUT", "/quantize", {"value": act[1]})
            ok = code == 200
        elif kind == "transport":
            code, res = self.call("POST", f"/transport/{act[1]}")
            ok = code == 200
        elif kind == "macro":
            return self.macro(act[1], act[2], act[3])
        elif kind == "load":
            body = {"track_id": act[3], "phrase_index": act[4], "bars": act[5] if len(act) > 5 else 8}
            code, res = self.call("POST", f"/decks/{act[1]}/scenes/{act[2]}/load", body, cost=self.load_cost)
            ok = code == 200 and (self.dry or res.get("stems_loaded") == 4)
        else:
            raise ValueError(kind)
        if not ok:
            log(f"   !! {act} -> {code} {res}")
        return ok


class Clock:
    """Song position in beats from the websocket frames, extrapolated between them."""

    def __init__(self, ws_url: str | None, dry: bool, speed: float, tempo: float):
        self.dry, self.speed = dry, speed
        self.tempo, self.song, self.at, self.playing = tempo, 0.0, time.monotonic(), dry
        self.lock = threading.Lock()
        if not dry and ws_url:
            threading.Thread(target=lambda: asyncio.run(self._listen(ws_url)), daemon=True).start()

    async def _listen(self, url: str) -> None:
        import websockets

        while True:
            try:
                async with websockets.connect(url) as ws:
                    async for raw in ws:
                        m = json.loads(raw)
                        s = m.get("state") if m.get("type") == "live" else m if m.get("type") == "meters" else None
                        if s is None:
                            continue
                        with self.lock:
                            self.song, self.tempo, self.playing, self.at = float(s["song_time"]), float(s["tempo"]) or self.tempo, bool(s["is_playing"]), time.monotonic()
            except Exception as e:  # noqa: BLE001 - reconnect, the set must not stop
                log(f"   clock reconnect: {e}")
                await asyncio.sleep(1)

    def set_tempo(self, bpm: float) -> None:
        with self.lock:
            self.song, self.at, self.tempo = self._beats(), time.monotonic(), bpm

    def _beats(self) -> float:
        dt = (time.monotonic() - self.at) * (self.speed if self.dry else 1.0) + (0 if self.dry else CLOCK_LATENCY)
        return self.song + (dt * self.tempo / 60.0 if self.playing else 0.0)

    def beats(self) -> float:
        with self.lock:
            return self._beats()

    def seconds_until(self, beat: float) -> float:
        with self.lock:
            return (beat - self._beats()) * 60.0 / self.tempo

    def wait_until(self, beat: float) -> bool:
        """Sleep until the song reaches `beat`. False if Live stays stopped for too long."""
        stalled = None
        while True:
            left = self.seconds_until(beat)
            if left <= 0:
                return True
            if not self.playing:
                stalled = stalled or time.monotonic()
                if time.monotonic() - stalled > STALL_SECONDS:
                    return False
            else:
                stalled = None
            time.sleep(min(max(left / (self.speed if self.dry else 1.0), 0.005), 0.2))


def run(plan, api: Api, clock: Clock) -> int:
    """Play the plan. Returns 0 when it finished, 2 when Live stopped mid-set."""
    c = compile_plan(plan)
    api.load_cost = c["load_s"]
    loaded: set[tuple[int, int]] = set()
    state: dict[tuple, object] = {}
    secs = sum(PHRASE * 60.0 / c["tempo_at"](w) for w in range(c["last"]))
    log(f"Set: {c['last']} windows, about {secs / 60:.1f} min, {sum(len(v) for v in c['loads'].values())} loads")

    def apply(act: tuple) -> bool:
        """Send a mixer action unless Live is already in that state."""
        key = act[:3] if act[0] == "stem" else act[:2] if act[0] == "vol" else None
        if key is not None:
            if state.get(key) == act[-1]:
                return False
            state[key] = act[-1]
        api.do(act)
        return True

    raw_rows: set[tuple[int, int]] = set()

    def load(ld: dict) -> None:
        if "file" in ld:
            ok = api.raw_load(ld["deck"], ld["row"], ld["file"], ld["name"])
            if ok:
                loaded.add((ld["deck"], ld["row"]))
                raw_rows.add((ld["deck"], ld["row"]))
            log(f"   {'ok  ' if ok else 'FAIL'} sample deck {ld['deck'] + 1} row {ld['row'] + 1}: {ld['name']}")
            return
        act = ("load", ld["deck"], ld["row"], ld["track"], ld["phrase"], ld["bars"])
        ok = api.do(act) or api.do(act)
        if ok and ld.get("pitch"):
            code, res = api.call("PUT", f"/decks/{ld['deck']}/pitch", {"semitones": ld["pitch"], "scene": ld["row"]})
            if code != 200:
                log(f"   !! pitch deck {ld['deck'] + 1} row {ld['row'] + 1} -> {code} {res}")
        if ok:
            loaded.add((ld["deck"], ld["row"]))
        bars = "" if ld["bars"] == 8 else f" ({ld['bars']} bars)"
        log(f"   {'ok  ' if ok else 'FAIL'} load deck {ld['deck'] + 1} row {ld['row'] + 1}: {ld['name']} phrase {ld['phrase']}{bars}")

    def send_launches(p: int) -> None:
        for act in sorted(c["launches"].get(p, []), key=lambda a: a[0] != "stop"):
            if act[0] == "fire" and (act[1], act[2]) not in loaded:
                log(f"   skip (not loaded) {describe(act)}")
                continue
            if (act[1], act[2]) in raw_rows:
                log(f"   {describe(act)}" + ("" if api.raw("fire_clip" if act[0] == "fire" else "stop_clip", act[1], act[2]) else "  FAILED"))
                continue
            log(f"   {describe(act)}" + ("" if api.do(act) else "  FAILED"))

    log("Preparing Live")
    prep = [("transport", "stop_all"), ("quantize", 1), ("tempo", plan.TEMPO0), ("xf", 0.5)]
    if not getattr(plan, "KEEP_POSITION", False):
        prep.insert(0, ("transport", "stop"))  # a second stop rewinds Live to 1.1.1
    for act in prep:
        api.do(act)
    clock.set_tempo(plan.TEMPO0)
    for d in sorted({a["deck"] for a in plan.APPEARANCES}):
        for stem in range(4):
            apply(("stem", d, stem, False))
    for act in c["setup"]:
        apply(act)
    for w in sorted(k for k in c["loads"] if k < 0):
        for ld in c["loads"][w]:
            load(ld)
    if getattr(plan, "SILENT", False) and api.live is not None and not api.dry:
        api.live.send("set_master_volume", {"volume": 0.0})
        log("Master volume: 0 for a silent capture")
    if getattr(plan, "ARRANGE", False):
        api.arrange(True)
        log("Arrangement Record: on")
    log("Starting transport")
    api.do(("transport", "start"))
    recording = False
    if getattr(plan, "RECORD", False):
        code, res = api.call("POST", "/record/start")
        recording = code == 200
        log(f"Recording to the Resample track: {'on' if recording else 'FAILED ' + str(res)}")
    t0 = time.monotonic()
    while not clock.playing and time.monotonic() - t0 < 8:
        time.sleep(0.1)
    time.sleep(0 if api.dry else 1.2)
    k0 = math.floor(clock.beats() / PHRASE) + 1
    if clock.seconds_until(k0 * PHRASE) < 4.0:
        k0 += 1
    log(f"First window lands in {clock.seconds_until(k0 * PHRASE):.1f} s")
    send_launches(0)

    for w in range(c["last"] + 1):
        if not clock.wait_until((k0 + w) * PHRASE + 0.15):
            log("Live stopped. Leaving the set where it is.")
            return 2
        log(f"-- window {w} / {c['last']}  tempo {clock.tempo:.0f}")
        start = (k0 + w) * PHRASE
        pending = sorted(c["timed"].get(w, []), key=lambda x: x[0])
        queue = list(c["loads"].get(w, []))
        early = [t for t in pending if t[0] <= 0.5]
        pending = [t for t in pending if t[0] > 0.5]
        for _, act in early:
            if apply(act):
                log(f"   {describe(act)}")
            if act[0] == "tempo":
                clock.set_tempo(act[1])
        urgent = [ld for ld in queue if ld["need"] <= w + 1]
        queue = [ld for ld in queue if ld["need"] > w + 1]
        for ld in urgent:
            if clock.seconds_until(start + PHRASE) > c["load_s"] + 2.5:
                load(ld)
            else:
                log(f"   no time to load {ld['name']} phrase {ld['phrase']}")
        send_launches(w + 1)
        if w == c["last"]:
            break
        while pending or queue:
            pos = clock.beats() - start
            if pending and pos >= pending[0][0] - 0.1:
                _, act = pending.pop(0)
                if apply(act):
                    log(f"   {describe(act)}  @beat {pos:.1f}")
                if act[0] == "tempo":
                    clock.set_tempo(act[1])
                continue
            to_next = clock.seconds_until(start + (pending[0][0] if pending else PHRASE - 2))
            if queue and to_next > c["load_s"] + 1.0:
                load(queue.pop(0))
                continue
            if queue and not pending:
                c["loads"][w + 1] = queue + c["loads"].get(w + 1, [])
                log(f"   {len(queue)} load(s) carried to the next window")
                queue = []
                continue
            time.sleep(0.02 if api.dry else 0.05)

    clock.wait_until((k0 + c["last"]) * PHRASE + 2)
    if recording:
        code, _ = api.call("POST", "/record/stop")
        log(f"Recording stopped: {code}")
    for act in (("transport", "stop_all"), ("transport", "stop"), ("quantize", 4)):
        api.do(act)
    if getattr(plan, "ARRANGE", False):
        api.arrange(False)
    if getattr(plan, "SILENT", False) and api.live is not None and not api.dry:
        api.live.send("set_master_volume", {"volume": 0.85})
    log("Set finished")
    return 0


def read_health(port: int, token: str) -> dict | None:
    """Ask the app on `port` for `/api/health`; `None` when it cannot be reached or does not answer with JSON."""
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/health?t={token}")
    try:
        with urllib.request.urlopen(req, timeout=5.0) as r:
            body = json.loads(r.read())
    except Exception:  # noqa: BLE001 - not running is not this guard's business
        return None
    return body if isinstance(body, dict) else None


def play(plan, data_dir: Path, port: int, dry: bool = False, speed: float = 30.0) -> int:
    """Play `plan` against the backend on `port`, reading the token from `data_dir`.

    Scripted sets drive Ableton Live, so unless `dry` is set the app must be on the Live backend: on any other, nothing is sent and the
    result is 2. An app that is not running is left to fail as it always did.
    """
    token = "" if dry else (data_dir / "token").read_text().strip()
    if not dry:
        health = read_health(port, token)
        if health is not None and health.get("backend", "live") != "live":
            print("Scripted sets play through Ableton Live. Start the app with FABLETON_BACKEND=live.", file=sys.stderr)
            return 2
    live = None
    if not dry:
        from fableton.config import load_settings
        from fableton.live.client import LiveClient

        s = load_settings()
        live = LiveClient(s.live_host, s.live_port)
    api = Api(f"http://127.0.0.1:{port}", token, dry=dry, speed=speed, live=live)
    clock = Clock(None if dry else f"ws://127.0.0.1:{port}/ws?t={token}", dry, speed, plan.TEMPO0)
    return run(plan, api, clock)
