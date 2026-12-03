"""Poll Live and keep a small, diffable picture of what it is doing."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace

from fableton.live.client import LiveError
from fableton.live.layout import DECKS, STEMS, Layout
from fableton.live.session import LiveSession

POLL_INTERVAL_S = 0.5  # one bridge round trip costs ~400 ms; see docs/superpowers/spikes.md


@dataclass(frozen=True)
class DeckState:
    volume: float = 0.85
    muted: bool = False
    soloed: bool = False
    stems_muted: list[bool] = field(default_factory=lambda: [False] * 4)
    meter: float = 0.0
    playing_scenes: list[int] = field(default_factory=list)
    fired_scenes: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class LiveState:
    connected: bool = False
    template_ok: bool = False
    reason: str | None = "Not connected to Live yet"
    tempo: float = 0.0
    is_playing: bool = False
    song_time: float = 0.0
    quantize: int = 4
    recording: bool = False
    decks: list[DeckState] = field(default_factory=lambda: [DeckState() for _ in range(DECKS)])


def state_to_json(state: LiveState) -> dict:
    return {"type": "live", "state": asdict(state)}


def meters_frame(state: LiveState) -> dict:
    """The small per-poll frame: deck meters and the song position."""
    return {"type": "meters", "meters": [d.meter for d in state.decks], "song_time": state.song_time, "is_playing": state.is_playing, "tempo": state.tempo}


def _significant(state: LiveState) -> LiveState:
    """The state minus fields that change every poll (song position, meters)."""
    return replace(state, song_time=0.0, decks=[replace(d, meter=0.0) for d in state.decks])


class Mirror:
    """Polls Live over the session's client; `tick()` emits only when something changed."""

    def __init__(self, session: LiveSession, on_change: Callable[[LiveState], None] | None = None, interval: float = POLL_INTERVAL_S, on_meters: Callable[[dict], None] | None = None):
        self.session = session
        self.on_change = on_change
        self.on_meters = on_meters
        self.interval = interval
        self._latest = LiveState()
        self._lock = threading.Lock()
        self._stop = threading.Event()

    def latest(self) -> LiveState:
        with self._lock:
            return self._latest

    def poll_once(self) -> LiveState:
        """One round trip (one batch) turned into a LiveState; never raises."""
        previous = self.latest()
        if self.session.client.reconnects != getattr(self, "_seen_reconnects", self.session.client.reconnects):
            self.session.invalidate()
        layout = self.session.layout or self.session.refresh()
        self._seen_reconnects = self.session.client.reconnects
        try:
            commands: list[tuple[str, dict]] = [("get_session_info", {})]
            if layout is not None:
                commands += [("get_track_info", {"track_index": i}) for i in layout.all_stem_indices()]
                commands += [("get_track_meters", {"track_index": layout.index(d, 0)}) for d in range(DECKS)]
                commands += [("get_track_info", {"track_index": layout.resample})]
            results = self.session.client.batch(commands)
        except LiveError:
            self.session.refresh()
            return replace(previous, connected=False, template_ok=False, reason=self.session.reason or "Live is not running")
        info = results[0] or {}
        base = replace(
            previous,
            connected=True,
            template_ok=layout is not None,
            reason=None if layout is not None else self.session.reason,
            tempo=float(info.get("tempo") or 0.0),
            is_playing=bool(info.get("is_playing")),
            song_time=float(info.get("current_song_time") or 0.0),
            quantize=int(info.get("clip_trigger_quantization", previous.quantize) or 0),
            recording=bool(info.get("record_mode")),
        )
        if layout is None:
            return base
        n = len(layout.stems)
        infos = results[1 : 1 + n]
        meters = results[1 + n : 1 + n + DECKS]
        resample = results[1 + n + DECKS] if len(results) > 1 + n + DECKS else {}
        names = {idx: (info or {}).get("name") for idx, info in zip(layout.all_stem_indices(), infos) if isinstance(info, dict) and "name" in info}
        if isinstance(resample, dict) and "name" in resample:
            names[layout.resample] = resample["name"]
        if names and not self.session.check_names(names):
            return replace(base, template_ok=False, reason=self.session.reason)
        recording = any(bool((slot.get("clip") or {}).get("is_recording")) for slot in (resample or {}).get("clip_slots", []) if isinstance(slot, dict))
        return replace(base, recording=recording, decks=_decks_from(layout, infos, meters))

    def tick(self) -> LiveState:
        """Poll, store, and call `on_change` if anything but position or meters moved."""
        state = self.poll_once()
        with self._lock:
            changed = _significant(state) != _significant(self._latest) or not getattr(self, "_emitted_once", False)
            self._latest = state
            self._emitted_once = True
        if changed and self.on_change is not None:
            self.on_change(state)
        if self.on_meters is not None and state.connected:
            self.on_meters(meters_frame(state))
        return state

    async def run(self) -> None:
        """Poll forever on a worker thread, `interval` seconds between polls."""
        loop = asyncio.get_running_loop()
        while not self._stop.is_set():
            await loop.run_in_executor(None, self.tick)
            await asyncio.sleep(self.interval)

    def stop(self) -> None:
        self._stop.set()


def _decks_from(layout: Layout, infos: list[dict], meters: list[dict]) -> list[DeckState]:
    decks: list[DeckState] = []
    for d in range(DECKS):
        chunk = infos[d * len(STEMS) : (d + 1) * len(STEMS)]
        playing = sorted({int(i.get("playing_slot_index", -1)) for i in chunk if int(i.get("playing_slot_index", -1)) >= 0})
        fired = sorted({int(i.get("fired_slot_index", -1)) for i in chunk if int(i.get("fired_slot_index", -1)) >= 0})
        first = chunk[0] if chunk else {}
        meter = meters[d] if d < len(meters) and isinstance(meters[d], dict) else {}
        decks.append(
            DeckState(
                volume=float(first.get("volume", 0.85) or 0.0),
                muted=all(bool(i.get("mute")) for i in chunk) if chunk else False,
                soloed=any(bool(i.get("solo")) for i in chunk),
                stems_muted=[bool(i.get("mute")) for i in chunk] + [False] * (len(STEMS) - len(chunk)),
                meter=float(meter.get("peak") or 0.0),
                playing_scenes=playing,
                fired_scenes=fired,
            )
        )
    return decks
