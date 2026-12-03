"""The engine without its process: `Core` used directly, then the parts of the process that need no sound card.

Files are small DC WAVs written by each test, so a level in the output says which files are sounding.
"""

import contextlib
import multiprocessing
import queue
import subprocess
import sys
import threading
import time
import types
import weakref
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from fableton.engine import process
from fableton.engine.mixer import BLOCK, FADE, SR, Loop, Mixer, bar_samples
from fableton.engine.process import RETRY_S, STALL_S, Core, Output, problem, serve
from fableton.engine.state import EngineState

TEMPO = 999.0  # the fastest the mixer runs: a bar is 10595 samples, so a one-bar loop file is small
BAR = bar_samples(TEMPO)
NEW = 800.0  # the tempo the tempo tests change to
NEW_BAR = bar_samples(NEW)  # 13230 samples


def wav(path: Path, frames: int, level: float = 1.0, subtype: str = "FLOAT", channels: int = 2, rate: int = SR) -> str:
    """Write a file of one constant level and return its path as the engine is given it."""
    sf.write(path, np.full((frames, channels), level, dtype=np.float32), rate, subtype=subtype)
    return str(path)


def cell(core: Core, deck: int, scene: int, *paths: str | None, bars: int | None = 1) -> None:
    core.handle({"op": "cell", "deck": deck, "scene": scene, "paths": list(paths), "bars": bars})


def fire(core: Core, deck: int, scene: int) -> None:
    core.handle({"op": "fire", "deck": deck, "scene": scene})


def deck(core: Core, index: int) -> dict:
    return core.snapshot()["decks"][index]


WAIT = 20.0  # how long a test waits for the engine to say or do something. An upper bound, not a requirement: every wait ends the moment its condition holds. A process takes about 0.4 s to come up, and has been seen to take over 5 s with every core busy


def wait_for(check, seconds: float = WAIT) -> bool:
    """Whether `check()` came true within `seconds`."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.005)
    return bool(check())


def playing(tmp_path: Path, bars: int = 4) -> Core:
    """A core with one DC cell of `bars` bars sounding at full level on deck 0, past its launch ramp."""
    core = Core(tempo=TEMPO)
    cell(core, 0, 0, wav(tmp_path / "playing.wav", bars * BAR), bars=bars)
    fire(core, 0, 0)
    core.render(BLOCK)
    return core


# -- the tests the plan names --------------------------------------------------


def test_fire_loads_plays_and_unloads_after_stop(tmp_path):
    core = Core(tempo=TEMPO)
    cell(core, 0, 0, wav(tmp_path / "a.wav", BAR))
    assert core.loaded == set()  # a registered cell is a list of paths: nothing is in memory
    fire(core, 0, 0)
    assert core.loaded == {(0, 0)}  # `handle` read its files
    out = core.render(BAR)
    assert out[0, 0] == 0.0 and (out[FADE:-FADE] == 1.0).all()  # launched on the first sample, since the fire started the transport
    snap = core.snapshot()
    assert snap["is_playing"] is True and snap["decks"][0]["playing_scenes"] == [0] and snap["decks"][0]["meter"] == 1.0
    assert core.loaded == {(0, 0)}  # in use, so it stays
    core.handle({"op": "stop_cell", "deck": 0, "scene": 0})
    out = core.render(2 * BAR)  # the next sample is a bar line, so the stop is on it
    assert out[:FADE].any() and not out[FADE:].any()
    assert deck(core, 0)["playing_scenes"] == []  # and `snapshot` let go of a cell that is loaded but no longer in use
    assert core.loaded == set()
    fire(core, 0, 0)  # fired again, it is read again
    assert core.loaded == {(0, 0)}
    assert core.render(2 * BAR).max() == 1.0 and deck(core, 0)["playing_scenes"] == [0]


def test_handle_does_not_change_the_mix_until_render(tmp_path, monkeypatch):
    touched = []  # every call that reaches the mixer, by name

    def noted(name, method):
        def call(self, *args):
            touched.append(name)
            return method(self, *args)

        return call

    for name in [name for name, value in vars(Mixer).items() if callable(value) and not name.startswith("_")]:
        monkeypatch.setattr(Mixer, name, noted(name, getattr(Mixer, name)))
    core = Core(tempo=TEMPO)
    touched.clear()
    cell(core, 0, 0, wav(tmp_path / "a.wav", 4 * BAR), bars=4)
    cell(core, 1, 0, wav(tmp_path / "b.wav", 4 * BAR), bars=4)
    fire(core, 0, 0)
    snap = core.snapshot()
    assert snap["is_playing"] is False and snap["decks"][0]["fired_scenes"] == []  # queued, not done
    assert touched == []  # neither `handle` nor `snapshot` goes near the mixer
    core.render(BLOCK)
    assert touched == ["load", "fire", "start", "render", "snapshot", "in_use"]  # `render` does, in the order the changes were queued (a fire starts the transport)
    assert core.snapshot()["is_playing"] is True and deck(core, 0)["playing_scenes"] == [0]
    touched.clear()
    for cmd in [
        {"op": "deck_mute", "deck": 0, "on": True},
        {"op": "quantize", "beats": 8},
        {"op": "stem_mute", "deck": 1, "stem": 0, "on": True},
        {"op": "deck_volume", "deck": 1, "value": 0.5},
        {"op": "deck_solo", "deck": 1, "on": False},
        {"op": "crossfader", "value": 0.5},
        {"op": "fire_scene", "scene": 0},
        {"op": "stop_cell", "deck": 1, "scene": 0},
        {"op": "tempo", "tempo": TEMPO, "cells": [{"deck": 0, "scene": 0, "paths": [str(tmp_path / "a.wav")], "bars": 4}]},
        {"op": "cell", "deck": 1, "scene": 0, "paths": None, "bars": None},
        {"op": "stop_all"},
        {"op": "start"},
        {"op": "record_start", "path": str(tmp_path / "take.flac")},
        {"op": "record_stop"},
    ]:
        core.handle(cmd)
    snap = core.snapshot()
    assert snap["decks"][0]["muted"] is False and snap["quantize"] == 4 and touched == []
    out = core.render(2 * BLOCK)
    assert np.allclose(out[:BLOCK, 0], 1 - np.arange(BLOCK) / BLOCK)  # the change is made on the first sample of the next block
    assert out[0, 0] == 1.0 and not out[BLOCK:].any()
    snap = core.snapshot()
    assert snap["decks"][0]["muted"] is True and snap["quantize"] == 8
    assert touched[:6] == ["set_deck_mute", "set_quantize", "set_stem_mute", "set_deck_volume", "set_deck_solo", "set_crossfader"]
    assert {"fire", "in_use", "stop", "retempo", "unload", "stop_all", "start"} <= set(touched)


BAD = [  # (a command that cannot be carried out, a word its reason has to contain)
    ({"op": "quantize", "beats": 3}, "quantize"),
    ({"op": "fire", "deck": 9, "scene": 0}, "deck"),
    ({"op": "stem_mute", "deck": 0, "stem": 4, "on": True}, "stem"),
    ({"op": "nope"}, "nope"),
    ({"op": "fire", "deck": -1, "scene": 0}, "deck"),  # the mixer would take it for deck 7
    ({"op": "stop_cell", "deck": 0}, "scene"),
    ({"op": "fire", "deck": True, "scene": 0}, "deck"),
    ({"op": "fire", "deck": 0.0, "scene": 0}, "deck"),
    ({"op": "fire_scene", "scene": 8}, "scene"),
    ({"op": "deck_volume", "deck": 0, "value": float("nan")}, "value"),
    ({"op": "deck_volume", "deck": 0, "value": "loud"}, "value"),
    ({"op": "deck_mute", "deck": 0, "on": "yes"}, "on"),
    ({"op": "deck_solo", "deck": 8, "on": True}, "deck"),
    ({"op": "crossfader"}, "value"),
    ({"op": "crossfader", "value": float("inf")}, "value"),
    ({"op": "crossfader", "value": True}, "value"),
    ({"op": "quantize", "beats": True}, "beats"),
    ({"op": "quantize", "beats": 4.0}, "beats"),
    ({"op": "cell", "deck": 0, "scene": 0, "paths": ["a.wav"] * 5, "bars": 1}, "paths"),
    ({"op": "cell", "deck": 0, "scene": 0, "paths": [7], "bars": 1}, "paths"),
    ({"op": "cell", "deck": 0, "scene": 0, "paths": "a.wav", "bars": 1}, "paths"),
    ({"op": "cell", "deck": 0, "scene": 0, "paths": ["a.wav"], "bars": 0}, "bars"),
    ({"op": "cell", "deck": 0, "scene": 0, "paths": ["a.wav"], "bars": 1.5}, "bars"),
    ({"op": "cell", "deck": 0, "scene": 0}, "paths"),
    ({"op": "cell", "deck": 0, "scene": 0, "paths": ["a.wav"]}, "bars is a whole number"),  # left out is not the same as None
    ({"op": "crossfader", "value": 10**400}, "crossfader"),  # too large to look at as a number
    ({"op": "tempo", "tempo": 5, "cells": []}, "tempo"),
    ({"op": "tempo", "tempo": float("nan"), "cells": []}, "tempo"),
    ({"op": "tempo", "tempo": 120.0}, "cells"),
    ({"op": "tempo", "tempo": 120.0, "cells": [{"deck": 8, "scene": 0, "paths": [], "bars": 1}]}, "deck"),
    ({"op": "tempo", "tempo": 120.0, "cells": [{"deck": 0, "scene": 0, "paths": None, "bars": 1}]}, "paths"),
    ({"op": "tempo", "tempo": 120.0, "cells": ["(0, 0)"]}, "cell"),
    ({"op": "record_start"}, "path"),
    ({"deck": 0, "scene": 0}, "op"),
    ("fire", "command"),
]


def mix(snap: dict) -> dict:
    """A snapshot without what moves by itself: the clock, the meters and the reason."""
    return {**snap, "song_time": None, "reason": None, "decks": [{**d, "meter": None} for d in snap["decks"]]}


def test_bad_commands_are_dropped_with_a_reason(tmp_path):
    core = playing(tmp_path)
    before = mix(core.snapshot())
    assert core.snapshot()["reason"] is None
    for cmd, word in BAD:
        core.handle(cmd)  # does not raise
        assert (core.render(BLOCK) == 1.0).all(), cmd  # nor does this, and the mix is untouched
        snap = core.snapshot()
        assert word in snap["reason"], cmd
        assert mix(snap) == before, cmd
    core.handle({"op": "crossfader", "value": 0.5})
    assert core.snapshot()["reason"] is None  # the next command that is taken clears it


def test_missing_file_plays_the_other_stems(tmp_path):
    core = Core(tempo=TEMPO)
    (tmp_path / "junk.wav").write_text("not audio")
    cell(core, 0, 0, wav(tmp_path / "a.wav", BAR, 0.25), str(tmp_path / "gone.wav"), str(tmp_path / "junk.wav"), wav(tmp_path / "d.wav", BAR, 0.5))
    fire(core, 0, 0)
    out = core.render(BAR)
    assert (out[FADE:-FADE] == 0.75).all()
    reason = core.snapshot()["reason"]
    assert "(0, 0)" in reason and "gone.wav" in reason and "junk.wav" in reason
    assert deck(core, 0)["playing_scenes"] == [0]


def test_fire_scene_fires_only_registered_cells(tmp_path):
    core = Core(tempo=TEMPO)
    core.handle({"op": "fire_scene", "scene": 1})
    core.render(BLOCK)
    assert core.snapshot()["is_playing"] is False  # nothing registered there: nothing happens, not even the transport
    quiet = wav(tmp_path / "a.wav", BAR, 0.25)
    cell(core, 0, 1, quiet)
    cell(core, 3, 1, quiet)
    cell(core, 5, 2, quiet)
    core.handle({"op": "fire_scene", "scene": 1})
    assert core.loaded == {(0, 1), (3, 1)}
    out = core.render(BAR)
    assert out[0, 0] == 0.0 and (out[FADE:-FADE] == 0.5).all()  # both, from the same sample
    snap = core.snapshot()
    assert [d["playing_scenes"] for d in snap["decks"]] == [[1], [], [], [1], [], [], [], []]
    assert all(d["fired_scenes"] == [] for d in snap["decks"])


def test_cell_with_no_paths_is_forgotten_and_stops(tmp_path):
    core = playing(tmp_path)
    core.handle({"op": "cell", "deck": 0, "scene": 0, "paths": None, "bars": None})
    out = core.render(BLOCK)
    assert out[0, 0] == 1.0 and out[1, 0] < 1.0 and not out[FADE:].any()  # it fades out now, not on the bar line
    assert deck(core, 0)["playing_scenes"] == [] and core.loaded == set()
    core.handle({"op": "fire_scene", "scene": 0})
    assert not core.render(2 * BAR).any() and core.snapshot()["decks"][0]["fired_scenes"] == []  # forgotten: the scene no longer fires it
    cell(core, 1, 0, wav(tmp_path / "long.wav", BAR + 1))  # a cell whose loop the mixer will not take: fired, it waits for one it can play
    fire(core, 1, 0)
    core.render(BLOCK)
    assert deck(core, 1)["fired_scenes"] == [0]
    core.handle({"op": "cell", "deck": 1, "scene": 0, "paths": None, "bars": None})  # forgetting it drops the fire too
    core.render(BLOCK)
    assert deck(core, 1)["fired_scenes"] == []


def test_tempo_op_forgets_cells_not_listed(tmp_path):
    core = Core(tempo=TEMPO)
    cell(core, 0, 0, wav(tmp_path / "a.wav", BAR, 0.25))
    cell(core, 1, 0, wav(tmp_path / "b.wav", BAR, 0.5))
    fire(core, 0, 0)
    core.render(BLOCK)
    core.handle({"op": "tempo", "tempo": NEW, "cells": [{"deck": 0, "scene": 0, "paths": [wav(tmp_path / "a2.wav", NEW_BAR, 0.25)], "bars": 1}]})
    assert core.snapshot()["tempo"] == TEMPO  # nothing is changed by `handle`
    core.render(BLOCK)
    assert core.snapshot()["tempo"] == TEMPO  # and the mixer waits for the bar line
    core.render(BAR)
    assert core.snapshot()["tempo"] == NEW and deck(core, 0)["playing_scenes"] == [0]
    assert (core.render(BLOCK) == 0.25).all()  # the playing cell carried on, on its new loop
    core.handle({"op": "fire_scene", "scene": 0})  # (1, 0) was not in the list, so it is no longer registered
    out = core.render(2 * NEW_BAR)
    snap = core.snapshot()
    assert snap["decks"][1]["playing_scenes"] == [] and snap["decks"][1]["fired_scenes"] == []
    assert out.max() == 0.25 and snap["decks"][0]["playing_scenes"] == [0]


def test_recording_writes_a_flac(tmp_path):
    core = playing(tmp_path)
    path = tmp_path / "take.flac"
    core.handle({"op": "record_start", "path": str(path)})
    assert core.snapshot()["recording"] is True and core.snapshot()["last_recording"] is None
    blocks = [core.render(BLOCK) for _ in range(10)]
    core.handle({"op": "record_stop"})
    info = sf.info(path)
    assert (info.frames, info.format, info.subtype, info.samplerate, info.channels) == (10 * BLOCK, "FLAC", "PCM_24", SR, 2)
    snap = core.snapshot()
    assert snap["last_recording"] == str(path) and snap["recording"] is False and snap["reason"] is None
    assert np.allclose(sf.read(path, dtype="float32")[0], np.concatenate(blocks), atol=1e-6)  # what was heard
    core.render(BLOCK)
    assert sf.info(path).frames == 10 * BLOCK  # and nothing after the stop


def test_recording_failure_keeps_playing(tmp_path):
    core = playing(tmp_path)
    (tmp_path / "notes.txt").write_text("a file, not a folder")
    core.handle({"op": "record_start", "path": str(tmp_path / "notes.txt" / "take.flac")})
    snap = core.snapshot()
    assert snap["recording"] is False and snap["reason"].startswith("Could not record to take.flac") and snap["last_recording"] is None
    assert (core.render(BLOCK) == 1.0).all()


# -- what crosses between the two sides ----------------------------------------


def test_reading_a_snapshot_twice_gives_the_same_meters(tmp_path):
    core = playing(tmp_path)
    first, second = core.snapshot(), core.snapshot()
    assert first == second and first["decks"][0]["meter"] == 1.0  # a second reader does not find the meters set back to zero
    first["decks"][0]["meter"] = 0.0
    first["decks"][0]["stems_muted"][0] = True
    assert core.snapshot() == second  # and a reader's copy is its own
    core.handle({"op": "crossfader", "value": 0.4})
    core.render(0)  # a change is made, but no audio is rendered: the meters still stand
    snap = core.snapshot()
    assert snap["crossfader"] == 0.4 and snap["decks"][0]["meter"] == 1.0
    core.handle({"op": "deck_volume", "deck": 0, "value": 0.0})
    core.render(BLOCK)
    core.render(BLOCK)
    assert core.snapshot()["decks"][0]["meter"] == 0.0  # each snapshot is the peak of the audio rendered since the one before


def test_in_the_process_a_snapshot_is_taken_every_fourth_block(tmp_path):
    core = Core(tempo=TEMPO)
    core.snapshot_frames = 4 * BLOCK
    cell(core, 0, 0, wav(tmp_path / "a.wav", 4 * BAR), bars=4)
    fire(core, 0, 0)
    for _ in range(3):
        core.render(BLOCK)
    assert core.snapshots == 0 and core.snapshot()["is_playing"] is False  # the audio side has not reported yet
    core.render(BLOCK)
    snap = core.snapshot()
    assert core.snapshots == 1 and snap["is_playing"] is True and snap["decks"][0]["meter"] == 1.0
    assert snap["song_time"] == pytest.approx(4 * BLOCK * 4 / BAR)
    for _ in range(4):
        core.render(BLOCK)
    assert core.snapshots == 2 and core.snapshot()["song_time"] == pytest.approx(8 * BLOCK * 4 / BAR)


def test_a_reason_is_reported_once_before_a_later_command_clears_it(tmp_path):
    core = Core(tempo=TEMPO)
    core.handle({"op": "nope"})
    core.handle({"op": "start"})  # taken, but nobody has read the reason yet
    assert "nope" in core.snapshot()["reason"]
    assert "nope" in core.snapshot()["reason"]  # reading does not clear it
    core.handle({"op": "nope again"})
    assert "nope again" in core.snapshot()["reason"]  # a newer problem replaces it
    core.handle({"op": "stop_transport"})
    assert core.snapshot()["reason"] is None


def test_a_loop_of_the_wrong_length_is_dropped_with_a_reason(tmp_path):
    core = Core(tempo=TEMPO)
    cell(core, 0, 0, wav(tmp_path / "long.wav", BAR + 1))
    fire(core, 0, 0)
    assert not core.render(2 * BAR).any()  # the mixer refuses it on the audio side: nothing is raised there, and nothing plays
    snap = core.snapshot()
    assert "(0, 0)" in snap["reason"] and str(BAR + 1) in snap["reason"]
    assert snap["decks"][0]["fired_scenes"] == [0] and snap["decks"][0]["playing_scenes"] == []  # it still waits for audio it can play
    assert core.loaded == set()  # and what it could not play is not kept
    cell(core, 0, 0, wav(tmp_path / "right.wav", BAR))  # the cell is in use, so its new files are read and loaded at once
    out = core.render(BLOCK)
    assert out[0, 0] == 0.0 and out[BLOCK - 1, 0] == 1.0  # late, on the next sample
    assert deck(core, 0)["playing_scenes"] == [0] and core.snapshot()["reason"] is None


def test_a_cell_replaced_straight_after_its_fire_plays_the_new_files(tmp_path):
    core = Core(tempo=TEMPO)
    cell(core, 0, 0, wav(tmp_path / "a.wav", BAR, 0.25))
    fire(core, 0, 0)
    cell(core, 0, 0, wav(tmp_path / "b.wav", BAR, 0.5))  # before the audio side has made the fire, let alone reported it
    core.snapshot()
    out = core.render(BAR)
    assert (out[FADE:-FADE] == 0.5).all() and deck(core, 0)["playing_scenes"] == [0]


def test_a_cell_fired_again_is_not_unloaded_on_an_old_report(tmp_path):
    core = Core(tempo=TEMPO)
    core.snapshot_frames = 4 * BLOCK  # as in the process: the control side sees the mixer a few blocks late
    cell(core, 0, 0, wav(tmp_path / "a.wav", BAR))
    fire(core, 0, 0)
    core.render(BAR)
    core.handle({"op": "stop_cell", "deck": 0, "scene": 0})
    for _ in range(4):
        core.render(BLOCK)  # the audio side stops it and reports it as out of use
    fire(core, 0, 0)  # fired again before the control side has looked at that report
    reported = core.snapshots
    assert deck(core, 0)["playing_scenes"] == [] and core.loaded == {(0, 0)}  # the report is older than the fire: nothing is unloaded on its word
    for _ in range(2 * BAR // BLOCK):
        core.render(BLOCK)
    assert core.snapshots > reported and deck(core, 0)["playing_scenes"] == [0] and core.loaded == {(0, 0)}


def test_a_cell_op_brings_back_a_playing_cell_the_tempo_op_left_out(tmp_path):
    core = Core(tempo=TEMPO)
    cell(core, 0, 0, wav(tmp_path / "a.wav", 2 * BAR, 0.25), bars=2)
    cell(core, 1, 0, wav(tmp_path / "b.wav", 2 * BAR, 0.5), bars=2)
    fire(core, 0, 0)
    fire(core, 1, 0)
    core.render(BLOCK)
    faster_a, faster_b = wav(tmp_path / "a2.wav", 2 * NEW_BAR, 0.25), wav(tmp_path / "b2.wav", 2 * NEW_BAR, 0.5)
    core.handle({"op": "tempo", "tempo": NEW, "cells": [{"deck": 0, "scene": 0, "paths": [faster_a], "bars": 2}]})
    core.render(BAR)  # across the bar line the switch waits for
    assert (core.render(BLOCK) == 0.25).all()  # the cell that was not given has gone silent
    snap = core.snapshot()
    assert snap["tempo"] == NEW and snap["decks"][1]["playing_scenes"] == [] and snap["decks"][1]["fired_scenes"] == [0]  # but it is still fired
    assert core.loaded == {(0, 0)}
    cell(core, 1, 0, faster_b, bars=2)  # registered again with loops for the new tempo; no fire is sent
    core.render(BLOCK)
    assert (core.render(BLOCK) == 0.75).all()  # it is back, part of the way through its loop
    assert deck(core, 1)["playing_scenes"] == [0] and core.loaded == {(0, 0), (1, 0)}


def test_the_tempo_changes_without_a_cell_cut_for_another_tempo(tmp_path):
    core = Core(tempo=TEMPO)
    old = wav(tmp_path / "a.wav", BAR)
    cell(core, 0, 0, old)
    fire(core, 0, 0)
    core.render(BLOCK)
    core.handle({"op": "tempo", "tempo": NEW, "cells": [{"deck": 0, "scene": 0, "paths": [old], "bars": 1}]})  # its loop is still the old length
    reason = core.snapshot()["reason"]
    assert "(0, 0)" in reason and str(BAR) in reason and str(NEW_BAR) in reason
    core.render(BAR)
    assert not core.render(BLOCK).any()
    snap = core.snapshot()
    assert snap["tempo"] == NEW and snap["decks"][0]["fired_scenes"] == [0] and snap["decks"][0]["playing_scenes"] == []


def test_a_tempo_op_with_nothing_playing_switches_at_once_and_keeps_a_loop_with_no_grid(tmp_path, monkeypatch):
    core = Core(tempo=TEMPO)
    whole = wav(tmp_path / "whole.wav", 3000, 0.5, subtype="PCM_16")
    cell(core, 0, 0, whole, bars=None)
    core.handle({"op": "tempo", "tempo": NEW, "cells": [{"deck": 0, "scene": 0, "paths": [whole], "bars": None}]})
    core.render(0)
    assert core.snapshot()["tempo"] == NEW  # the transport is stopped: no bar line to wait for
    fire(core, 0, 0)
    out = core.render(7000)
    assert out[FADE:1000].min() == pytest.approx(0.5, abs=1e-4)  # a 16-bit file with no grid, wrapping at its own length
    assert np.array_equal(out[4000:5000], out[1000:2000]) and out[3000, 0] == 0.0
    monkeypatch.setattr(sf, "read", lambda *a, **k: pytest.fail("a playing loop with no grid is not read again for a new tempo"))
    core.handle({"op": "tempo", "tempo": TEMPO, "cells": [{"deck": 0, "scene": 0, "paths": [whole], "bars": None}]})
    core.render(2 * NEW_BAR)
    assert core.snapshot()["tempo"] == TEMPO and deck(core, 0)["playing_scenes"] == [0]


def test_transport_stop_fades_out_in_the_blocks_that_follow(tmp_path):
    core = playing(tmp_path)
    core.handle({"op": "stop_transport"})
    out = core.render(BLOCK)  # rendering goes on while the transport is stopped, so the fade is heard
    assert out[0, 0] == 1.0 and np.allclose(out[:FADE, 0], 1 - np.arange(FADE) / FADE) and not out[FADE:].any()
    snap = core.snapshot()
    assert snap["is_playing"] is False and snap["song_time"] == 0.0 and snap["decks"][0]["fired_scenes"] == [0]
    assert core.loaded == {(0, 0)}  # armed is in use
    core.handle({"op": "start"})
    assert core.render(BLOCK)[2 * FADE, 0] == 1.0 and deck(core, 0)["playing_scenes"] == [0]
    core.handle({"op": "stop_all"})
    core.render(4 * BAR)
    assert deck(core, 0)["playing_scenes"] == [] and core.snapshot()["is_playing"] is True


@pytest.fixture
def samples(monkeypatch):
    """A weak reference to the samples of every loop the core makes, in the order it makes them: dead once they are freed."""
    refs = []
    make = Loop.make

    def spy(audio, bars):
        loop = make(audio, bars)
        refs.append(weakref.ref(loop.audio))
        return loop

    monkeypatch.setattr(Loop, "make", spy)
    return refs


def test_a_mixer_that_fails_gives_silence_and_a_reason_not_an_exception(tmp_path, monkeypatch):
    core = playing(tmp_path)
    render = Mixer.render

    def broken(self, frames):
        raise RuntimeError("out of luck")

    monkeypatch.setattr(Mixer, "render", broken)
    out = core.render(BLOCK)  # the sound card's thread must never see an exception
    assert out.shape == (BLOCK, 2) and out.dtype == np.float32 and not out.any()
    assert "out of luck" in core.snapshot()["reason"]
    monkeypatch.setattr(Mixer, "render", render)
    assert (core.render(BLOCK) == 1.0).all()


def test_samples_are_freed_by_the_control_side_never_by_render(tmp_path, samples):
    core = Core(tempo=TEMPO)
    cell(core, 0, 0, wav(tmp_path / "a.wav", BAR))
    fire(core, 0, 0)
    core.render(BLOCK)
    core.snapshot()
    cell(core, 0, 0, wav(tmp_path / "b.wav", BAR, 0.5))  # replaced while it plays: the old loop sounds until the bar line
    out = core.render(2 * BAR)
    assert (out[BAR - BLOCK + 2 * FADE : 2 * BAR - BLOCK - FADE] == 0.5).all()  # the swap is long over and the mixer has dropped the old loop
    assert [ref() is not None for ref in samples] == [True, True]  # yet `render` freed nothing
    core.snapshot()
    assert [ref() is not None for ref in samples] == [False, True]  # the control side did, once the mixer had let go
    core.handle({"op": "stop_cell", "deck": 0, "scene": 0})
    core.render(2 * BAR)
    core.snapshot()  # sees the cell is out of use and asks the audio side to unload it
    assert core.loaded == set() and samples[1]() is not None
    core.render(BLOCK)  # the mixer forgets it
    assert samples[1]() is not None
    core.snapshot()
    assert samples[1]() is None


def test_audio_a_refused_reload_left_playing_is_freed_when_the_cell_stops(tmp_path, samples):
    core = playing(tmp_path)
    core.snapshot()
    cell(core, 0, 0, wav(tmp_path / "long.wav", 4 * BAR + 1, 0.5), bars=4)  # new files the mixer will not take
    assert (core.render(2 * BAR) == 1.0).all()  # so the old ones play on
    assert "(0, 0)" in core.snapshot()["reason"] and deck(core, 0)["playing_scenes"] == [0]
    assert [ref() is not None for ref in samples] == [True, False]  # the refused audio is gone; what is playing is kept
    core.handle({"op": "stop_cell", "deck": 0, "scene": 0})
    core.render(2 * BAR)
    for _ in range(2):  # one look to see the mixer still holds audio for a cell that is out of use, one after it has been told to drop it
        core.snapshot()
        core.render(BLOCK)
    core.snapshot()
    assert [ref() is not None for ref in samples] == [False, False]


def test_fire_does_not_read_a_cell_that_is_in_memory(tmp_path, monkeypatch):
    reads = []
    read = sf.read
    monkeypatch.setattr(sf, "read", lambda path, **kwargs: reads.append(Path(path).name) or read(path, **kwargs))
    core = Core(tempo=TEMPO)
    cell(core, 0, 0, wav(tmp_path / "a.wav", 2 * BAR), None, wav(tmp_path / "c.wav", 2 * BAR), bars=2)
    assert reads == []
    fire(core, 0, 0)
    assert reads == ["a.wav", "c.wav"]
    core.render(BLOCK)
    fire(core, 0, 0)  # a relaunch of a cell that is playing
    core.handle({"op": "fire_scene", "scene": 0})
    assert reads == ["a.wav", "c.wav"]
    out = core.render(BAR)
    line = BAR - BLOCK
    assert (out[: line + 1] == 2.0).all() and out[line + FADE // 2, 0] < 2.0  # it started again from the top on the bar line
    assert deck(core, 0)["playing_scenes"] == [0]


def test_a_playing_cell_is_reloaded_on_the_bar_line(tmp_path):
    core = playing(tmp_path)
    cell(core, 0, 0, wav(tmp_path / "quiet.wav", 4 * BAR, 0.5), bars=4)
    out = core.render(BAR)
    line = BAR - BLOCK
    assert (out[:line] == 1.0).all()  # the old files, up to the bar line
    assert (out[line + FADE :] == 0.5).all()  # then the new ones, at the same place in the loop
    assert deck(core, 0)["playing_scenes"] == [0] and core.loaded == {(0, 0)}


def test_stop_cell_stops_the_deck_only_for_the_scene_that_is_playing_or_fired(tmp_path):
    core = playing(tmp_path)
    core.handle({"op": "stop_cell", "deck": 0, "scene": 3})
    core.render(2 * BAR)
    assert deck(core, 0)["playing_scenes"] == [0]  # another scene of that deck: nothing to stop
    cell(core, 0, 3, wav(tmp_path / "other.wav", 4 * BAR, 0.5), bars=4)
    fire(core, 0, 3)  # fired, and waiting for the bar line
    core.render(BLOCK)
    assert deck(core, 0)["fired_scenes"] == [3] and deck(core, 0)["playing_scenes"] == [0]
    core.handle({"op": "stop_cell", "deck": 0, "scene": 3})
    core.render(2 * BAR)
    snap = core.snapshot()
    assert snap["decks"][0]["fired_scenes"] == [] and snap["decks"][0]["playing_scenes"] == []  # the deck is stopped


def test_a_fire_with_nothing_registered_does_nothing(tmp_path):
    core = Core(tempo=TEMPO)
    fire(core, 0, 0)
    core.render(BLOCK)
    snap = core.snapshot()
    assert snap["is_playing"] is False and snap["decks"][0]["fired_scenes"] == [] and snap["reason"] is None  # not even the transport starts
    core = playing(tmp_path)
    core.handle({"op": "stop_cell", "deck": 0, "scene": 0})  # a stop is waiting for the bar line
    fire(core, 0, 5)  # nothing is registered there
    out = core.render(BAR)
    line = BAR - BLOCK
    assert (out[:line] == 1.0).all() and not out[line + FADE :].any()  # the stop still happens
    snap = core.snapshot()
    assert snap["decks"][0]["fired_scenes"] == [] and snap["decks"][0]["playing_scenes"] == [] and snap["reason"] is None


def test_a_cell_with_no_file_that_can_be_read_is_not_launched(tmp_path):
    core = Core(tempo=TEMPO)
    cell(core, 0, 1, str(tmp_path / "gone-a.wav"), str(tmp_path / "gone-b.wav"), bars=4)
    fire(core, 0, 1)  # from a stopped transport
    core.render(BLOCK)
    snap = core.snapshot()
    assert snap["is_playing"] is False and snap["decks"][0]["fired_scenes"] == []  # nothing is started for it
    assert "(0, 1)" in snap["reason"] and "gone-a.wav" in snap["reason"] and "gone-b.wav" in snap["reason"] and core.loaded == set()
    cell(core, 0, 0, wav(tmp_path / "a.wav", 4 * BAR), bars=4)
    cell(core, 1, 1, wav(tmp_path / "b.wav", 4 * BAR, 0.5), bars=4)
    fire(core, 0, 0)
    core.render(BLOCK)
    core.handle({"op": "fire_scene", "scene": 1})  # the transport is running: (1, 1) can be played, (0, 1) cannot
    out = core.render(2 * BAR)
    snap = core.snapshot()
    assert snap["decks"][0]["playing_scenes"] == [0] and snap["decks"][0]["fired_scenes"] == []  # deck 0 keeps what it was playing
    assert snap["decks"][1]["playing_scenes"] == [1] and out.max() == 1.5  # and the rest of the scene fires
    assert "(0, 1)" in snap["reason"] and core.loaded == {(0, 0), (1, 1)}

    cell(core, 2, 0, wav(tmp_path / "long.wav", 4 * BAR + 1), bars=4)  # a cell the mixer will not take: fired, it waits
    fire(core, 2, 0)
    core.render(BLOCK)
    assert deck(core, 2)["fired_scenes"] == [0]
    cell(core, 2, 0, str(tmp_path / "gone-c.wav"), bars=4)  # given files that cannot be read at all, it stops waiting
    core.render(BLOCK)
    snap = core.snapshot()
    assert snap["decks"][2]["fired_scenes"] == [] and snap["decks"][2]["playing_scenes"] == [] and "(2, 0)" in snap["reason"]

    cell(core, 1, 1, str(tmp_path / "gone-d.wav"), bars=4)  # a playing cell given such files keeps the audio it has
    out = core.render(2 * BAR)
    assert deck(core, 1)["playing_scenes"] == [1] and out[-BLOCK:].max() == 1.5 and "(1, 1)" in core.snapshot()["reason"]

    cell(core, 3, 0, bars=4)  # a cell with no files at all
    fire(core, 3, 0)
    core.render(BLOCK)
    snap = core.snapshot()
    assert snap["decks"][3]["fired_scenes"] == [] and "(3, 0)" in snap["reason"]


def test_a_fire_reads_first_when_stopped_and_fires_first_when_running(tmp_path, monkeypatch):
    order = []

    def noted(name, method):
        return lambda self, cell, *rest: order.append((name, cell)) or method(self, cell, *rest)

    for name in ("load", "fire"):
        monkeypatch.setattr(Mixer, name, noted(name, getattr(Mixer, name)))
    core = Core(tempo=TEMPO)
    for index in range(3):
        cell(core, index, 0, wav(tmp_path / f"{index}-0.wav", 4 * BAR), bars=4)
        cell(core, index, 1, wav(tmp_path / f"{index}-1.wav", 4 * BAR), bars=4)
    core.handle({"op": "fire_scene", "scene": 0})
    assert len(core._changes) == 1  # one piece, so the audio side cannot make half of it in one block and half in the next
    core.render(BLOCK)
    assert order == [("load", (0, 0)), ("load", (1, 0)), ("load", (2, 0)), ("fire", (0, 0)), ("fire", (1, 0)), ("fire", (2, 0))]  # stopped: the fire starts the clock, so the audio goes first
    order.clear()
    core.handle({"op": "fire_scene", "scene": 1})
    core.render(BLOCK)
    assert order == [("fire", (0, 1)), ("fire", (1, 1)), ("fire", (2, 1)), ("load", (0, 1)), ("load", (1, 1)), ("load", (2, 1))]  # running: the boundary must not wait for the disk
    order.clear()
    core.handle({"op": "stop_transport"})
    core.render(BLOCK)
    core.snapshot()  # scene 0 is out of use now (scene 1 is what is left armed), so it is unloaded
    core.render(BLOCK)
    fire(core, 1, 0)  # a single cell, from stopped
    core.render(BLOCK)
    assert order == [("load", (1, 0)), ("fire", (1, 0))]


def test_a_load_reports_after_every_file_and_a_peek_changes_nothing(tmp_path):
    core = playing(tmp_path)
    seen = []
    core.reading = lambda: seen.append(core.peek())  # what the process hangs its keep-alive on
    a, c = wav(tmp_path / "a.wav", 4 * BAR, 0.25), wav(tmp_path / "c.wav", 4 * BAR, 0.5)
    cell(core, 1, 0, a, None, c, bars=4)
    cell(core, 2, 0, str(tmp_path / "gone.wav"), c, bars=4)
    assert seen == []  # registering reads nothing
    core.handle({"op": "fire_scene", "scene": 0})
    assert len(seen) == 4  # once after each file it tried, readable or not; a stem the cell does not have is not a file
    assert all(state["is_playing"] is True and state["decks"][0]["meter"] == 1.0 for state in seen)  # the state as the audio side last left it
    assert set(seen[0]) == set(core.snapshot())
    core.render(BAR)
    core.handle({"op": "tempo", "tempo": TEMPO, "cells": [{"deck": 1, "scene": 0, "paths": [c, a], "bars": 4}]})  # other files for a cell in use
    assert len(seen) == 6

    core.handle({"op": "stop_all"})
    core.render(2 * BAR)
    core.handle({"op": "nope"})
    first = core.peek()
    assert "nope" in first["reason"] and core.peek() == first and core.loaded != set()  # it tidies nothing away: the idle cells are still loaded
    first["decks"][0]["meter"] = 9.0
    assert core.peek()["decks"][0]["meter"] != 9.0  # and what it hands out is the caller's own
    core.handle({"op": "start"})
    assert "nope" in core.snapshot()["reason"]  # nor does it count as having reported the reason: the next command did not clear it
    assert core.loaded == set()  # `snapshot` is what tidies


def test_a_fire_straight_after_a_stop_reads_first_though_the_report_still_says_playing(tmp_path, monkeypatch):
    order = []

    def noted(name, method):
        return lambda self, cell, *rest: order.append((name, cell)) or method(self, cell, *rest)

    for name in ("load", "fire"):
        monkeypatch.setattr(Mixer, name, noted(name, getattr(Mixer, name)))
    core = Core(tempo=TEMPO)
    core.snapshot_frames = 4 * BLOCK  # as in the process: the control side sees the mixer a few blocks late
    cell(core, 0, 0, wav(tmp_path / "a.wav", 4 * BAR), bars=4)
    cell(core, 1, 0, wav(tmp_path / "b.wav", 4 * BAR), bars=4)
    fire(core, 0, 0)
    for _ in range(4):
        core.render(BLOCK)
    assert core.snapshot()["is_playing"] is True
    order.clear()
    core.handle({"op": "stop_transport"})
    fire(core, 1, 0)  # the last report is older than the stop, and still says the transport is running
    core.render(BLOCK)
    assert order == [("load", (1, 0)), ("fire", (1, 0))]


def test_from_a_stopped_transport_every_deck_starts_on_the_same_sample_from_its_top(tmp_path, monkeypatch):
    read = sf.read

    def slow(path, **kwargs):
        time.sleep(0.02)  # a disk that takes its time: several blocks a file
        return read(path, **kwargs)

    monkeypatch.setattr(sf, "read", slow)
    core = Core(tempo=TEMPO)
    ramp = np.repeat(np.linspace(0.1, 0.2, 4 * BAR, dtype=np.float32)[:, None], 2, axis=1)  # a sample's value says where in the loop it is from
    for index in range(4):
        sf.write(tmp_path / f"{index}.wav", ramp, SR, subtype="FLOAT")
        cell(core, index, 0, str(tmp_path / f"{index}.wav"), bars=4)
    blocks, done = [], threading.Event()

    def audio():  # the audio side, on a thread of its own as in the process
        while not done.is_set():
            blocks.append(core.render(BLOCK))
            time.sleep(0.002)

    thread = threading.Thread(target=audio)
    thread.start()
    try:
        core.handle({"op": "fire_scene", "scene": 0})
        assert wait_for(lambda: sum(d["playing_scenes"] == [0] for d in core.snapshot()["decks"]) == 4)
        assert wait_for(lambda: core.snapshot()["song_time"] > 2.0)  # more than 5000 samples into the transport's run
    finally:
        done.set()
        thread.join()
    out = np.concatenate(blocks)[:, 0]
    start = int(np.flatnonzero(out)[0]) - 1  # the sample the launch ramps start from nothing on
    at = np.arange(2 * FADE, 3000)
    assert np.allclose(out[start + at], 4 * ramp[at, 0], atol=1e-6)  # all four decks, each from the top of its loop: no head cut off, none joining later


def test_a_held_transport_stops_and_cannot_be_started(tmp_path):
    core = playing(tmp_path)
    cell(core, 1, 0, wav(tmp_path / "b.wav", 4 * BAR, 0.5), bars=4)
    core.hold("Can't open audio device 'Fake Speakers': unplugged")
    out = core.render(BLOCK)
    assert out[0, 0] == 1.0 and out[1, 0] < 1.0 and not out[FADE:].any()  # stopped, with the stop's own fade
    snap = core.snapshot()
    assert snap["is_playing"] is False and snap["decks"][0]["fired_scenes"] == [0] and snap["reason"] is None  # what was playing is left armed
    for cmd in ({"op": "fire", "deck": 1, "scene": 0}, {"op": "fire_scene", "scene": 0}, {"op": "start"}):
        core.handle(cmd)
        assert not core.render(BLOCK).any(), cmd
        snap = core.snapshot()
        assert snap["is_playing"] is False and snap["decks"][1]["fired_scenes"] == [] and "Fake Speakers" in snap["reason"], cmd
        core.handle({"op": "crossfader", "value": 0.5})
        assert core.snapshot()["reason"] is None
    for cmd in [  # everything that does not start the transport is still taken
        {"op": "quantize", "beats": 8},
        {"op": "deck_volume", "deck": 1, "value": 0.5},
        {"op": "stem_mute", "deck": 1, "stem": 0, "on": True},
        {"op": "cell", "deck": 2, "scene": 0, "paths": [str(tmp_path / "b.wav")], "bars": 4},
        {"op": "tempo", "tempo": TEMPO, "cells": [{"deck": deck_, "scene": 0, "paths": [str(tmp_path / name)], "bars": 4} for deck_, name in ((0, "playing.wav"), (2, "b.wav"))]},
        {"op": "record_start", "path": str(tmp_path / "take.flac")},
        {"op": "record_stop"},
        {"op": "stop_cell", "deck": 5, "scene": 0},
    ]:
        core.handle(cmd)
        assert core.snapshot()["reason"] is None, cmd
    core.render(BLOCK)
    snap = core.snapshot()
    assert snap["quantize"] == 8 and snap["decks"][1]["volume"] == 0.5 and snap["decks"][1]["stems_muted"][0] is True and snap["last_recording"] is not None
    core.hold("Audio device 'Fake Speakers' stopped: its stream ended")  # held again: the newer reason is the one given
    core.handle({"op": "start"})
    assert "its stream ended" in core.snapshot()["reason"]
    core.hold(None)
    core.handle({"op": "fire_scene", "scene": 0})  # (0, 0), armed, and (2, 0), registered while it was held
    assert core.render(BLOCK)[2 * FADE, 0] == 1.5 and core.snapshot()["is_playing"] is True


def test_the_reason_of_a_start_dropped_for_a_hold_goes_when_the_hold_does(tmp_path):
    core = Core(tempo=TEMPO)
    core.hold("Audio device 'Fake Speakers' stopped: its stream ended")
    core.handle({"op": "start"})
    assert "Fake Speakers" in core.snapshot()["reason"]
    core.hold(None)  # the card is back: what was only true while it was missing is not left standing
    assert core.snapshot()["reason"] is None

    core.hold("Can't open audio device 'Fake Speakers': unplugged")
    core.handle({"op": "nope"})  # a reason that has nothing to do with the card
    core.hold(None)
    assert "nope" in core.snapshot()["reason"]  # is kept

    core.hold("Can't open audio device 'Fake Speakers': unplugged")
    core.handle({"op": "start"})  # dropped for the card ...
    core.handle({"op": "cell", "deck": 0, "scene": 0, "paths": [str(tmp_path / "gone.wav")], "bars": 4})
    core.handle({"op": "record_start", "path": str(tmp_path / "no-such-folder" / "take.flac")})  # ... and then something else went wrong
    core.hold(None)
    assert "take.flac" in core.snapshot()["reason"]


def test_mix_commands_reach_the_mixer(tmp_path):
    core = Core(tempo=TEMPO)
    for cmd in [
        {"op": "stem_mute", "deck": 1, "stem": 2, "on": True},
        {"op": "deck_volume", "deck": 2, "value": 0.5},
        {"op": "deck_volume", "deck": 3, "value": 7},  # held to 1
        {"op": "deck_mute", "deck": 4, "on": True},
        {"op": "deck_solo", "deck": 5, "on": True},
        {"op": "crossfader", "value": 0.25},
        {"op": "quantize", "beats": 16},
        {"op": "start"},
        {"op": "quit"},  # for the process around the core: the core itself has nothing to do
    ]:
        assert problem(cmd) is None
        core.handle(cmd)
    core.render(BLOCK)
    snap = core.snapshot()
    assert snap["reason"] is None and snap["is_playing"] is True and snap["crossfader"] == 0.25 and snap["quantize"] == 16
    assert snap["decks"][1]["stems_muted"] == [False, False, True, False]
    assert (snap["decks"][2]["volume"], snap["decks"][3]["volume"]) == (0.5, 1.0)
    assert snap["decks"][4]["muted"] is True and snap["decks"][5]["soloed"] is True
    assert set(snap) == {field.name for field in fields(EngineState)} - {"connected", "device", "tempo_target"}


def test_files_the_engine_cannot_play_are_missing_stems(tmp_path):
    core = Core(tempo=TEMPO)
    (tmp_path / "empty.wav").touch()
    cell(
        core,
        0,
        0,
        wav(tmp_path / "mono.wav", BAR, 0.25, channels=1),
        wav(tmp_path / "fast.wav", BAR, 0.5, rate=48000),
        wav(tmp_path / "wide.wav", BAR, 0.5, channels=3),
        str(tmp_path / "empty.wav"),
    )
    fire(core, 0, 0)
    out = core.render(BAR)
    assert (out[FADE:-FADE] == 0.25).all() and np.array_equal(out[:, 0], out[:, 1])  # the mono file, on both sides
    reason = core.snapshot()["reason"]
    assert "fast.wav" in reason and "48000" in reason and "wide.wav" in reason and "empty.wav" in reason and "mono.wav" not in reason


def test_a_recording_that_cannot_be_written_stops_and_the_audio_goes_on(tmp_path, monkeypatch):
    core = playing(tmp_path)
    core.handle({"op": "record_start", "path": str(tmp_path / "take.flac")})
    core.handle({"op": "record_start", "path": str(tmp_path / "second.flac")})  # one at a time: the first carries on
    snap = core.snapshot()
    assert snap["recording"] is True and "take.flac" in snap["reason"] and not (tmp_path / "second.flac").exists()

    def full(self, data):
        raise OSError("No space left on device")

    monkeypatch.setattr(sf.SoundFile, "write", full)
    assert (core.render(BLOCK) == 1.0).all()
    assert wait_for(lambda: core.snapshot()["recording"] is False)
    snap = core.snapshot()
    assert "take.flac" in snap["reason"] and "No space left" in snap["reason"] and snap["last_recording"] is None
    assert (core.render(BLOCK) == 1.0).all()
    core.handle({"op": "record_stop"})  # nothing to stop: not a problem
    assert core.snapshot()["reason"] is None


def test_closing_the_core_finishes_a_recording(tmp_path):
    core = playing(tmp_path)
    core.handle({"op": "record_start", "path": str(tmp_path / "take.flac")})
    core.render(BLOCK)
    core.close()
    assert sf.info(tmp_path / "take.flac").frames == BLOCK and core.snapshot()["recording"] is False


def test_well_formed_commands_have_no_problem():
    for cmd in [
        {"op": "cell", "deck": 0, "scene": 7, "paths": ["a.wav", None, Path("c.wav")], "bars": 8},
        {"op": "cell", "deck": 7, "scene": 0, "paths": [], "bars": None},
        {"op": "cell", "deck": 0, "scene": 0, "paths": None, "bars": None},
        {"op": "fire", "deck": 0, "scene": 0},
        {"op": "stop_cell", "deck": 7, "scene": 7},
        {"op": "fire_scene", "scene": 3},
        {"op": "stop_all"},
        {"op": "stop_transport"},
        {"op": "deck_volume", "deck": 0, "value": 1},
        {"op": "quantize", "beats": 0},
        {"op": "tempo", "tempo": 20, "cells": []},
        {"op": "tempo", "tempo": 999.0, "cells": [{"deck": 0, "scene": 0, "paths": ["a.wav"], "bars": None}]},
        {"op": "record_start", "path": "take.flac"},
        {"op": "record_stop"},
    ]:
        assert problem(cmd) is None, cmd


# -- the process, without a sound card or a process ----------------------------


@pytest.fixture
def card(monkeypatch):
    """A stand-in for the `sounddevice` module: streams that the test asks for audio itself, and no PortAudio anywhere."""
    fake = types.SimpleNamespace(streams=[], error=None, start_error=None, rescans=0, events=[], asked=[], open_takes=0.0, on_open=None)

    class Stream:
        def __init__(self, **settings):
            fake.asked.append("open")
            time.sleep(fake.open_takes)
            if fake.on_open is not None:
                fake.on_open()  # the test's own doing, in the middle of the try: before it is known how the try ends
            if fake.error is not None:
                raise fake.error
            self.settings, self._active, self.closed, self.device, self.broken = settings, False, False, 2, None
            fake.streams.append(self)

        @property
        def active(self):
            if self.broken is not None:
                raise self.broken
            return self._active

        @active.setter
        def active(self, value):
            self._active = value

        def start(self):
            if fake.start_error is not None:
                raise fake.start_error
            fake.events.append("start")
            self.active = True

        def abort(self):
            self.active = False

        def close(self):
            self.timer_at_close = any(thread.name == "fableton-engine-timer" for thread in threading.enumerate())
            self.active, self.closed = False, True

        def ask(self, frames: int = BLOCK, underflow: bool = False) -> np.ndarray:
            """What the sound card's own thread does once a block."""
            out = np.full((frames, 2), 9.0, dtype=np.float32)
            self.settings["callback"](out, frames, None, types.SimpleNamespace(output_underflow=underflow))
            return out

    def rescan():
        fake.rescans += 1
        fake.asked.append("rescan")

    fake.OutputStream = Stream
    fake.query_devices = lambda device, kind: {"name": ("Fake Microphone", "Fake Headphones", "Fake Speakers")[device]}
    fake._terminate, fake._initialize = rescan, lambda: None
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    return fake


class Wire:
    """A stand-in for the engine's end of the pipe to the backend, which keeps everything that crossed it, in the order it crossed.

    Attributes:
        inbox: What the backend sent: a test puts commands here. An exception put here is raised by `recv`, as when the backend has gone.
        log: `("in", command)` for each command `serve` took, at the moment it took it, and `("out", message)` for each message it sent.
    """

    def __init__(self):
        self.inbox: queue.SimpleQueue = queue.SimpleQueue()
        self.log: list[tuple[str, dict]] = []

    def poll(self, timeout: float = 0.0) -> bool:
        if timeout and self.inbox.empty():
            time.sleep(timeout)
        return not self.inbox.empty()

    def recv(self) -> dict:
        item = self.inbox.get()
        if isinstance(item, Exception):
            raise item
        self.log.append(("in", item))
        return item

    def send(self, message: dict) -> None:
        self.log.append(("out", message))

    def close(self) -> None:
        pass

    def crossed(self) -> list[str]:
        """The log in short: "mark" for a state sent with the opening mark, "state" for one without, and a command's `op`."""
        return [("mark" if "opening" in item else "state") if way == "out" else item["op"] for way, item in self.log]


@contextlib.contextmanager
def serving(wire: Wire, device: str | None):
    """`serve` on a thread, on `wire`: the engine process's loop, without the process. It is told to quit at the end."""
    thread = threading.Thread(target=serve, args=(wire, device))
    thread.start()
    try:
        yield thread
    finally:
        wire.inbox.put({"op": "quit"})
        thread.join(WAIT)
        assert not thread.is_alive()


def pumped(wire: Wire, stream, check, seconds: float = WAIT) -> dict:
    """Have the stand-in sound card ask for blocks, as a card's own thread would, until `serve` sends a state that passes `check`."""
    seen, deadline = len(wire.log), time.monotonic() + seconds
    while time.monotonic() < deadline:
        stream.ask()
        time.sleep(0.002)
        for way, message in wire.log[seen:]:
            seen += 1
            if way == "out" and check(message["state"]):
                return message["state"]
    raise AssertionError("no such state came")


def test_output_plays_through_the_sound_card_and_never_stops_the_stream(card, tmp_path):
    core = Core(tempo=TEMPO)
    output = Output(core, None)
    try:
        assert output.connected is False and output.reason == "Audio engine is starting"
        output.service(now=10.0)
        (stream,) = card.streams
        assert (output.connected, output.reason, output.name) == (True, None, "Fake Speakers")
        wanted = {"samplerate": 44100, "channels": 2, "dtype": "float32", "blocksize": 512, "device": None}
        assert {key: stream.settings[key] for key in wanted} == wanted and stream.active
        assert not stream.ask().any()  # silence, and the stream is already running: nothing is playing yet
        cell(core, 0, 0, wav(tmp_path / "a.wav", 4 * BAR), bars=4)
        fire(core, 0, 0)
        assert stream.ask()[2 * FADE, 0] == 1.0
        core.handle({"op": "stop_transport"})
        tail = stream.ask()
        assert tail[0, 0] == 1.0 and np.allclose(tail[:FADE, 0], 1 - np.arange(FADE) / FADE) and not tail[FADE:].any()
        output.service(now=10.5)
        assert stream.active and not stream.closed and output.connected and len(card.streams) == 1  # the stream outlives the transport
        assert not stream.ask().any() and core.snapshot()["is_playing"] is False
    finally:
        output.close()
    assert stream.closed and output.connected is False


def test_a_numbered_device_is_asked_for_by_its_index(card):
    output = Output(Core(), "1")
    try:
        output.service(now=0.0)
        assert card.streams[0].settings["device"] == 1 and output.connected
    finally:
        output.close()


def test_a_sound_card_that_goes_away_stops_the_transport_and_is_retried(card, tmp_path):
    core = Core(tempo=TEMPO)
    output = Output(core, "Fake Speakers")
    try:
        output.service(now=10.0)
        (stream,) = card.streams
        assert stream.settings["device"] == "Fake Speakers"
        cell(core, 0, 0, wav(tmp_path / "a.wav", 4 * BAR), bars=4)
        fire(core, 0, 0)
        stream.ask()
        output.service(now=10.1)
        assert core.snapshot()["is_playing"] is True
        output.service(now=10.1 + STALL_S - 0.01)
        assert output.connected is True  # a pause shorter than that is not a lost card
        output.service(now=10.1 + STALL_S + 0.01)  # it has stopped asking for audio
        gone = 10.1 + STALL_S + 0.01
        assert output.connected is False and "Fake Speakers" in output.reason and stream.closed
        assert wait_for(lambda: core.snapshot()["is_playing"] is False)  # the timer took over, so the stop was made
        assert deck(core, 0)["fired_scenes"] == [0]  # and the cell is left armed
        core.handle({"op": "start"})  # with no card the transport stays stopped
        assert "Fake Speakers" in core.snapshot()["reason"]
        card.error = RuntimeError("Device unavailable")
        output.service(now=gone + RETRY_S - 0.1)
        assert card.rescans == 0  # not yet
        output.service(now=gone + RETRY_S + 0.1)
        assert card.rescans == 1 and output.connected is False and "Device unavailable" in output.reason and "Fake Speakers" in output.reason
        card.error = None
        output.service(now=gone + RETRY_S + 0.2)
        assert len(card.streams) == 1  # one try every two seconds
        output.service(now=gone + 2 * RETRY_S + 0.2)
        assert card.rescans == 2 and len(card.streams) == 2 and (output.connected, output.reason) == (True, None)
        again = card.streams[1]
        assert not again.ask().any() and core.snapshot()["is_playing"] is False  # nothing starts by itself
        assert core.snapshot()["reason"] is None  # and the reason the start was dropped for went with the card's coming back
        core.handle({"op": "start"})
        assert again.ask()[2 * FADE, 0] == 1.0
    finally:
        output.close()


def test_a_stream_that_ends_is_a_lost_sound_card(card):
    output = Output(Core(), None)
    try:
        output.service(now=0.0)
        card.streams[0].ask()
        card.streams[0].active = False
        output.service(now=0.1)
        assert output.connected is False and "Fake Speakers" in output.reason
    finally:
        output.close()


def test_a_stream_that_will_not_start_is_closed_and_tried_again(card):
    card.start_error = RuntimeError("Internal PortAudio error")
    core = Core()
    output = Output(core, None)
    try:
        output.service(now=0.0)
        (stream,) = card.streams
        assert stream.closed and output.connected is False and "the default audio device" in output.reason and "Internal PortAudio error" in output.reason
        assert stream.timer_at_close is False  # the failed stream is closed before the timer starts rendering again, never beside it
        core.handle({"op": "crossfader", "value": 1.0})
        assert wait_for(lambda: core.snapshot()["crossfader"] == 1.0)  # the timer is rendering again
        card.start_error = None
        output.service(now=RETRY_S + 0.1)
        assert output.connected is True and len(card.streams) == 2 and card.streams[1].active
    finally:
        output.close()
    output.service(now=3 * RETRY_S)  # closed is closed
    assert len(card.streams) == 2 and output.connected is False


def test_without_its_sound_card_the_engine_takes_commands_but_starts_nothing(card, tmp_path):
    card.error = ValueError("No output device matching 'no-such-device-xyz'")
    core = Core(tempo=TEMPO)
    output = Output(core, "no-such-device-xyz")
    try:
        cell(core, 0, 0, wav(tmp_path / "a.wav", 4 * BAR), bars=4)
        fire(core, 0, 0)  # before the card has even been tried
        output.service(now=0.0)
        assert output.connected is False and "no-such-device-xyz" in output.reason and output.name == "no-such-device-xyz"
        for cmd in ({"op": "fire", "deck": 0, "scene": 0}, {"op": "fire_scene", "scene": 0}, {"op": "start"}):
            core.handle(cmd)
            assert "no-such-device-xyz" in core.snapshot()["reason"], cmd  # dropped, and the reason names the card that is missing
        core.handle({"op": "crossfader", "value": 0.25})
        assert wait_for(lambda: core.snapshot()["crossfader"] == 0.25)  # a timer renders in the card's place, so everything else is carried out
        snap = core.snapshot()
        assert snap["is_playing"] is False and snap["decks"][0]["fired_scenes"] == [] and snap["decks"][0]["playing_scenes"] == []
        card.error = None  # the card turns up
        output.service(now=RETRY_S + 0.1)
        (stream,) = card.streams
        assert output.connected is True and not stream.ask().any() and core.snapshot()["is_playing"] is False  # and nothing starts by itself
        fire(core, 0, 0)
        assert stream.ask()[2 * FADE, 0] == 1.0  # from its top, when it is asked for
    finally:
        output.close()


def test_the_transport_is_stopped_after_every_failed_try_and_just_before_a_stream_starts(card, monkeypatch):
    stop = Mixer.stop_transport
    monkeypatch.setattr(Mixer, "stop_transport", lambda self: card.events.append("stop") or stop(self))
    card.error = RuntimeError("Device unavailable")
    output = Output(Core(), None)
    try:
        assert wait_for(lambda: card.events == ["stop"])  # once when the output takes a core with no card open
        output.service(now=0.0)
        assert wait_for(lambda: card.events == ["stop", "stop"])  # once for the try that failed
        output.service(now=RETRY_S + 0.1)
        assert wait_for(lambda: card.events == ["stop", "stop", "stop"])
        card.error = None
        output.service(now=2 * RETRY_S + 0.2)
        assert card.events == ["stop", "stop", "stop", "stop", "start"]  # and once more, made before the stream is started, not by its first block
    finally:
        output.close()


def test_every_try_at_the_sound_card_is_announced_before_it_is_made(card):
    output = Output(Core(), None)
    seen = []
    output.announce = lambda: seen.append((list(card.asked), output.opening, output.connected, output.reason))
    try:
        assert output.opening is False
        card.error = RuntimeError("Device unavailable")
        output.service(now=0.0)
        assert seen == [([], True, False, "Opening the default output")]  # said before anything is asked of PortAudio
        assert output.opening is False and "Device unavailable" in output.reason  # and over when the try is, whichever way it went
        output.service(now=1.0)
        assert len(seen) == 1  # no try, nothing to announce
        failed = output.reason
        output.service(now=RETRY_S + 0.1)  # a second try, and a third: the card is still not there
        output.service(now=2 * RETRY_S + 0.2)
        assert [(asked, opening, connected) for asked, opening, connected, _ in seen[1:]] == [(["open"], True, False), (["open", "rescan", "open"], True, False)]  # each announced, before the look for new cards, which is part of the try
        assert [reason for *_, reason in seen[1:]] == [failed, failed] and output.reason == failed  # but the reason stays what it was: nothing has changed
        card.error = None
        output.service(now=3 * RETRY_S + 0.3)
        assert seen[3] == (["open", "rescan", "open", "rescan", "open"], True, False, failed)
        assert (output.opening, output.connected, output.reason) == (False, True, None)  # until the card opens
        card.streams[0].active = False  # the card goes
        output.service(now=3 * RETRY_S + 0.4)
        assert output.connected is False and "stopped" in output.reason and len(seen) == 4
        output.service(now=4 * RETRY_S + 0.5)
        assert seen[4][1:] == (True, False, "Opening Fake Speakers") and output.connected is True  # opening it again is news: said so, by the name it had
    finally:
        output.close()


def test_a_card_that_stays_missing_is_tried_again_without_the_state_changing(card, monkeypatch):
    monkeypatch.setattr(process, "RETRY_S", 0.1)
    card.error = RuntimeError("Device unavailable")
    ours, theirs = multiprocessing.Pipe()
    thread = threading.Thread(target=serve, args=(theirs, "Fake Speakers"))
    began = time.monotonic()
    thread.start()
    try:
        messages = []
        while sum("opening" in message for message in messages) < 4:  # four tries at the card
            assert time.monotonic() - began < WAIT and ours.poll(WAIT)
            messages.append(ours.recv())
        reasons = [message["state"]["reason"] for message in messages]
        failed = "Can't open audio device 'Fake Speakers': Device unavailable"
        told = [reason for index, reason in enumerate(reasons) if index == 0 or reason != reasons[index - 1]]
        assert told == ["Audio engine is starting", "Opening Fake Speakers", failed]  # the reason changed when the situation did, and not once a try
        marked = [message for message in messages if "opening" in message]
        assert [message["state"]["reason"] for message in marked] == ["Opening Fake Speakers", failed, failed, failed]  # yet each try carried the mark
        still = [{**message["state"], "song_time": None, "decks": None} for message in messages[reasons.index(failed) :]]
        assert all(state == still[0] for state in still)  # so nothing a listener is told of changes while the card stays missing
    finally:
        ours.send({"op": "quit"})
        thread.join(WAIT)
        assert not thread.is_alive()


def test_serve_says_it_is_up_and_that_it_is_opening_the_card_before_it_opens_it(card):
    card.open_takes = 1.0
    ours, theirs = multiprocessing.Pipe()
    thread = threading.Thread(target=serve, args=(theirs, "Fake Speakers"))
    began = time.monotonic()
    thread.start()
    try:
        assert ours.poll(WAIT)
        first = ours.recv()
        assert "opening" not in first and (first["state"]["connected"], first["state"]["reason"]) == (False, "Audio engine is starting")
        assert ours.poll(WAIT)
        second = ours.recv()
        assert second.get("opening") is True and (second["state"]["connected"], second["state"]["reason"]) == (False, "Opening Fake Speakers")
        announced = time.monotonic()
        assert set(second["state"]) == set(first["state"])  # the mark rides beside the state, not in it: the state's fields are as they were
        assert ours.poll(WAIT)
        third = ours.recv()
        assert time.monotonic() - announced > 0.5 and time.monotonic() - began >= 1.0 and "opening" not in third  # both were out before the open; nothing more until it returns, then a plain state
        assert (third["state"]["connected"], third["state"]["reason"]) == (False, "Opening Fake Speakers")  # sent the moment the try was over, before the card is let into use
        opened = read_until(ours, lambda state: state["connected"])
        assert (opened["reason"], opened["device"]) == (None, "Fake Speakers")
    finally:
        ours.send({"op": "quit"})
        thread.join(WAIT)
        assert not thread.is_alive()


def test_a_try_that_is_over_is_caught_up_on_before_the_card_is_let_into_use(card):
    core = Core()
    output = Output(core, None)
    seen = []

    def catch_up():
        seen.append((output.opening, output.connected, output.reason, [stream.active for stream in card.streams]))
        core.handle({"op": "start"})  # as a command would be that came in during the try

    output.catch_up = catch_up
    try:
        card.error = RuntimeError("Device unavailable")
        output.service(now=0.0)
        failed = "Can't open the default audio device: Device unavailable"
        assert seen == [(False, False, failed, [])]  # called when a try has failed
        card.error = None
        output.service(now=RETRY_S + 0.1)
        assert seen[1:] == [(False, False, failed, [True])]  # and when one has opened the card: the stream is running, and the card not yet said to be there
        (stream,) = card.streams
        assert (output.connected, output.reason, output.name) == (True, None, "Fake Speakers")  # which it is once that call is over
        stream.ask()
        assert core.snapshot()["is_playing"] is False and core.snapshot()["reason"] is None  # the start handled inside it was still dropped for the card
        core.handle({"op": "start"})
        stream.ask()
        assert core.snapshot()["is_playing"] is True  # and the next one is taken

        stream.active = False  # the card goes, and comes back while whoever is caught up with fails
        output.service(now=RETRY_S + 0.2)
        output.catch_up = lambda: 1 / 0
        with pytest.raises(ZeroDivisionError):
            output.service(now=2 * RETRY_S + 0.3)
        assert output.connected is True and card.streams[1].active  # that is theirs to deal with: the card is in use all the same
    finally:
        output.close()


def test_serve_says_that_a_try_is_over_before_it_does_anything_else(card, monkeypatch):
    monkeypatch.setattr(process, "RETRY_S", 0.05)
    wire = Wire()
    tries = []

    def during():  # a command comes in while the card is being tried. The first try fails; the second opens it
        tries.append(len(tries))
        card.error = None if len(tries) > 1 else RuntimeError("Device unavailable")
        wire.inbox.put({"op": "deck_volume", "deck": len(tries), "value": 0.5})

    card.on_open = during
    with serving(wire, "Fake Speakers"):
        assert wait_for(lambda: any(message["state"]["connected"] for way, message in list(wire.log) if way == "out"))
    crossed = wire.crossed()
    marks = [index for index, what in enumerate(crossed) if what == "mark"]
    assert len(marks) == 2
    for index in marks:  # after the mark, a state without it, and only then the command: what the backend heard last is never the mark once the try is over
        assert crossed[index + 1 : index + 3] == ["state", "deck_volume"]
    failed = "Can't open audio device 'Fake Speakers': Device unavailable"
    after = [wire.log[index + 1][1]["state"] for index in marks]
    assert [(state["connected"], state["reason"]) for state in after] == [(False, failed), (False, failed)]  # for the try that opened the card too: it is not in use yet


def test_nothing_sent_before_the_card_was_open_can_start_the_transport(card, tmp_path):
    wire = Wire()
    fire_it = {"op": "fire", "deck": 0, "scene": 0}

    def during():  # all of this is waiting on the wire when the card opens
        for cmd in ({"op": "cell", "deck": 0, "scene": 0, "paths": [wav(tmp_path / "a.wav", 4000)], "bars": None}, fire_it, {"op": "fire_scene", "scene": 0}, {"op": "start"}, {"op": "crossfader", "value": 0.25}):
            wire.inbox.put(cmd)

    card.on_open = during
    with serving(wire, None):
        assert wait_for(lambda: card.streams and card.streams[0].active)
        (stream,) = card.streams
        state = pumped(wire, stream, lambda state: state["crossfader"] == 0.25)  # the last of them has reached the mixer, so the ones before it have been dealt with
        assert (state["connected"], state["reason"], state["is_playing"]) == (True, None, False)
        assert state["decks"][0]["fired_scenes"] == [] and state["decks"][0]["playing_scenes"] == [] and not stream.ask().any()  # nothing was started when the card arrived
        index = wire.crossed().index("mark")
        assert wire.crossed()[index + 1 : index + 7] == ["state", "cell", "fire", "fire_scene", "start", "crossfader"]  # all taken before the card was said to be there
        assert not any(message["state"]["connected"] for way, message in wire.log[: index + 7] if way == "out")
        wire.inbox.put(fire_it)  # sent to an open card
        assert pumped(wire, stream, lambda state: state["decks"][0]["playing_scenes"] == [0])["is_playing"] is True
        assert stream.ask().any()


@pytest.mark.parametrize("last", [{"op": "quit"}, EOFError()])
def test_serve_ends_on_a_quit_or_a_hang_up_that_came_while_the_card_was_being_opened(card, last):
    wire = Wire()
    card.on_open = lambda: wire.inbox.put(last)
    thread = threading.Thread(target=serve, args=(wire, None))
    thread.start()
    thread.join(WAIT)
    assert not thread.is_alive() and len(card.streams) == 1 and card.streams[0].closed  # at the end of the try, with the card it had just opened closed again


def test_a_card_that_is_slow_to_open_is_not_taken_for_lost(card):
    output = Output(Core(), None)
    try:
        output.service(now=10.0)  # the open began at 10.0 and took longer than the stall time
        (stream,) = card.streams
        output.service(now=10.0 + STALL_S + 0.2)  # the first look at the open stream: no block has been asked for yet, and none could have been
        assert output.connected is True and not stream.closed
        output.service(now=10.0 + 2 * STALL_S + 0.1)
        assert output.connected is True  # the stall clock started at that first look
        output.service(now=10.0 + 2 * STALL_S + 0.3)
        assert output.connected is False and stream.closed  # a full stall time after it with still nothing asked for, the card is lost
    finally:
        output.close()


def test_a_stream_whose_state_cannot_be_read_is_a_lost_sound_card(card):
    output = Output(Core(), None)
    try:
        output.service(now=0.0)
        (stream,) = card.streams
        stream.ask()
        stream.broken = RuntimeError("PortAudio not initialized")
        output.service(now=0.1)  # does not raise: an engine process that died here would only be started again to do the same
        assert output.connected is False and "PortAudio not initialized" in output.reason and stream.closed
    finally:
        output.close()


def test_underruns_are_counted(card):
    core = Core()
    output = Output(core, None)
    try:
        output.service(now=0.0)
        (stream,) = card.streams
        stream.ask()
        assert core.snapshot()["underruns"] == 0
        stream.ask(underflow=True)
        stream.ask()
        stream.ask(underflow=True)
        assert core.snapshot()["underruns"] == 2
    finally:
        output.close()
    assert EngineState().underruns == 0


def test_the_null_device_renders_on_a_timer_with_no_sound_card(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "sounddevice", None)  # importing it would now fail
    core = Core(tempo=TEMPO)
    output = Output(core, "null")
    try:
        output.service()
        assert (output.connected, output.reason, output.name) == (True, None, "null")
        cell(core, 0, 0, wav(tmp_path / "a.wav", 4 * BAR), bars=4)
        fire(core, 0, 0)
        assert wait_for(lambda: deck(core, 0)["playing_scenes"] == [0])
        first = core.snapshot()["song_time"]
        assert wait_for(lambda: core.snapshot()["song_time"] > first)
    finally:
        output.close()
    stopped = core.snapshots
    time.sleep(0.05)
    assert core.snapshots == stopped  # closed, nothing renders any more


@pytest.fixture
def served():
    """`serve` on a thread with the null device: the engine process's loop, without the process. Yields this end of its pipe."""
    ours, theirs = multiprocessing.Pipe()
    thread = threading.Thread(target=serve, args=(theirs, "null"))
    thread.start()
    yield ours, thread
    if thread.is_alive():
        ours.send({"op": "quit"})
    thread.join(WAIT)
    assert not thread.is_alive()


def read_until(conn, check, seconds: float = WAIT) -> dict:
    """The first state message that passes `check`."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if conn.poll(0.1):
            state = conn.recv()["state"]
            if check(state):
                return state
    raise AssertionError("no such state came")


def test_serve_takes_commands_and_sends_state_about_twenty_times_a_second(served, tmp_path):
    conn, _ = served
    assert conn.poll(WAIT)
    first = conn.recv()
    assert first["type"] == "state" and set(first["state"]) == {field.name for field in fields(EngineState)} - {"tempo_target"}
    assert (first["state"]["connected"], first["state"]["device"], first["state"]["reason"]) == (True, "null", None)
    conn.send({"op": "cell", "deck": 0, "scene": 0, "paths": [wav(tmp_path / "a.wav", 4000)], "bars": None})
    conn.send({"op": "fire", "deck": 0, "scene": 0})
    state = read_until(conn, lambda s: s["decks"][0]["playing_scenes"] == [0])
    assert state["is_playing"] is True
    assert read_until(conn, lambda s: s["decks"][0]["meter"] == 1.0)["song_time"] > 0
    conn.send({"op": "nope"})
    assert "nope" in read_until(conn, lambda s: s["reason"] is not None)["reason"]
    began, count = time.monotonic(), 0
    while time.monotonic() - began < 1.0:
        if conn.poll(0.1):
            conn.recv()
            count += 1
    assert 10 <= count <= 30  # 21.5 in a quiet second: one for each snapshot the audio side takes


def test_serve_ends_when_it_is_told_to_quit(served):
    conn, thread = served
    assert conn.poll(WAIT)
    conn.send({"op": "quit"})
    thread.join(WAIT)
    assert not thread.is_alive()


def test_serve_ends_when_the_other_end_of_the_pipe_goes_away(served):
    conn, thread = served
    assert conn.poll(WAIT)
    conn.close()  # the backend died
    thread.join(WAIT)
    assert not thread.is_alive()


def test_the_engine_modules_load_nothing_heavy():
    code = (
        "import sys, fableton.engine.process, fableton.engine.client\n"
        "heavy = ('torch', 'demucs', 'librosa', 'pedalboard', 'fastapi', 'sounddevice', 'fableton.library', 'fableton.live')\n"
        "print([name for name in heavy if name in sys.modules])\n"
    )
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"
