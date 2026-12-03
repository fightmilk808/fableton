"""Build the Fableton template inside an empty Live set."""

from __future__ import annotations

from fableton.live.client import LiveClient
from fableton.live.layout import DECKS, RESAMPLE_NAME, STEMS, expected_names

SCENES = 8
CROSSFADE_A = 0
CROSSFADE_B = 2
RESAMPLING_INPUT = "Resampling"


class SetNotEmpty(Exception):
    """Refusing to build the template into a set that already holds clips."""


def build_template(client: LiveClient) -> None:
    """Append the 32 stem tracks, the Resample track, 8 scenes and 2 returns.

    Refuses when any existing track has clips, so it can never land in a real project.
    New tracks are appended after whatever the set already has.
    """
    snap = client.send("get_session_snapshot")
    tracks = snap.get("tracks", [])
    if any(t.get("clips", 0) for t in tracks):
        raise SetNotEmpty("This set has clips. Open a new, empty set for the template.")
    names = expected_names()
    present = sorted({t.get("name") for t in tracks} & set(names))
    if present:
        raise SetNotEmpty(f"This set already has template tracks ({present[0]} …). Open the saved Fableton set instead of rebuilding it.")
    arrangement = client.batch([("get_arrangement_clips", {"track_index": t["index"]}) for t in tracks]) if tracks else []
    if any(isinstance(a, dict) and a.get("clips") for a in arrangement):
        raise SetNotEmpty("This set has arrangement clips. Open a new, empty set for the template.")
    first = int(snap.get("track_count", len(tracks)))
    for i, name in enumerate(names):
        client.send("create_audio_track", {"index": -1})
        client.send("set_track_name", {"track_index": first + i, "name": name})
    for deck in range(DECKS):
        assign = CROSSFADE_A if deck < DECKS // 2 else CROSSFADE_B
        for stem in range(len(STEMS)):
            idx = first + deck * len(STEMS) + stem
            client.send("set_crossfade_assign", {"track_index": idx, "assign": assign})
    resample = first + len(names) - 1
    client.send("set_track_routing", {"track_index": resample, "field": "input_routing_type", "display_name": RESAMPLING_INPUT})
    for _ in range(max(0, SCENES - int(snap.get("scene_count", 0)))):
        client.send("create_scene", {"index": -1})
    for _ in range(max(0, 2 - len(snap.get("return_tracks", [])))):
        client.send("create_return_track")
