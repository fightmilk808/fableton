"""Deck bus tracks: one audio track per deck that the deck's four stem tracks feed.

The bus carries the deck's rack (Ableton's Kamoni Live Strip by default), its crossfader
assignment and, later, its sends. Stem tracks keep their own faders and mutes. Built by
`fableton live-buses`; safe to run again, it only adds what is missing.
"""

from __future__ import annotations

from fableton.live.client import LiveClient
from fableton.live.layout import DECKS, STEMS

KAMONI_URI = "query:AudioFx#Audio%20Effect%20Rack:Performance%20&%20DJ:FileId_5545"
MONITOR_IN = 0
XF_A, XF_NONE, XF_B = 0, 1, 2


def bus_name(deck: int) -> str:
    return f"D{deck + 1} Bus"


def build_buses(client: LiveClient, rack_uri: str = KAMONI_URI, log=print) -> list[int]:
    """Create missing bus tracks, load the rack, route stems into them. Returns bus indices."""
    snap = client.send("get_session_snapshot")
    by_name = {t["name"]: t["index"] for t in snap["tracks"]}
    buses: list[int] = []
    for deck in range(DECKS):
        name = bus_name(deck)
        if name not in by_name:
            client.send("create_audio_track", {"index": -1})
            snap = client.send("get_session_snapshot")
            idx = max(t["index"] for t in snap["tracks"])
            client.send("set_track_name", {"track_index": idx, "name": name})
            by_name[name] = idx
            log(f"created {name} at {idx}")
        idx = by_name[name]
        buses.append(idx)
        client.send("set_track_monitoring", {"track_index": idx, "state": MONITOR_IN})
        client.send("set_crossfade_assign", {"track_index": idx, "assign": XF_A if deck < 4 else XF_B})
        info = client.send("get_track_info", {"track_index": idx})
        if not info.get("devices"):
            client.send("load_browser_item", {"track_index": idx, "item_uri": rack_uri})
            log(f"rack loaded on {name}")
        for stem in STEMS:
            sidx = by_name[f"D{deck + 1} {stem}"]
            client.send("set_track_routing", {"track_index": sidx, "field": "output_routing_type", "display_name": name})
            client.send("set_crossfade_assign", {"track_index": sidx, "assign": XF_NONE})
    return buses
