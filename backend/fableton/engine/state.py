"""What the engine is doing, as plain dataclasses, and the JSON the browser gets."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

DECKS = 8
SCENES = 8
STEMS = ("Vocals", "Drums", "Bass", "Other")
QUANTIZE_BEATS = (0, 1, 2, 4, 8, 16, 32)  # 0 is off; 4 is one bar


@dataclass(frozen=True)
class DeckState:
    """One deck: its mix settings, its meter and which scenes are playing and fired."""

    volume: float = 0.85
    muted: bool = False
    soloed: bool = False
    stems_muted: list[bool] = field(default_factory=lambda: [False] * len(STEMS))
    meter: float = 0.0
    playing_scenes: list[int] = field(default_factory=list)
    fired_scenes: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class EngineState:
    """The whole engine. `song_time` is in beats; `reason` says why it is not connected."""

    connected: bool = False
    reason: str | None = "Audio engine is starting"
    device: str | None = None
    tempo: float = 128.0
    tempo_target: float = 128.0
    is_playing: bool = False
    song_time: float = 0.0
    quantize: int = 4
    crossfader: float = 0.5
    recording: bool = False
    last_recording: str | None = None
    underruns: int = 0
    decks: list[DeckState] = field(default_factory=lambda: [DeckState() for _ in range(DECKS)])


def state_to_json(state: EngineState) -> dict:
    """The full-state message sent to the browser after any change."""
    return {"type": "engine", "state": asdict(state)}


def meters_frame(state: EngineState) -> dict:
    """The small frame sent many times a second: deck meters and the song position."""
    return {"type": "meters", "meters": [d.meter for d in state.decks], "song_time": state.song_time, "is_playing": state.is_playing, "tempo": state.tempo}
