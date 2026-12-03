"""The backend's handle on the engine: in this process first, then with a real engine process on the null device. No test opens a sound card."""

import json
import multiprocessing
import os
import select
import signal
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from fableton.engine import client
from fableton.engine.client import Engine, EngineUnavailable
from fableton.engine.mixer import BLOCK, SR, bar_samples
from fableton.engine.process import Core, list_devices
from fableton.engine.state import EngineState, meters_frame
from tests.test_engine_core import WAIT, wait_for, wav

BAR = bar_samples(128.0)  # 82688: the engine starts at 128
DEFAULTS = {"tempo": 128.0, "quantize": 4, "crossfader": 0.5, "decks": [{"volume": 0.85, "muted": False, "soloed": False, "stems_muted": [False] * 4}] * 8}


@pytest.fixture
def engines():
    """Makes engines and closes them all afterwards, so no test leaves an engine process behind."""
    made: list[Engine] = []

    def make(**kwargs) -> Engine:
        made.append(Engine(**kwargs))
        return made[-1]

    yield make
    for engine in made:
        engine.close()
    assert not [child for child in multiprocessing.active_children() if child.name == "fableton-engine"]


def gone(pid: int) -> bool:
    """Whether no process has this id any more."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def engine_on_a_slow_disk(conn, device) -> None:
    """The engine process, with a disk that takes its time: reading a file sleeps for as many milliseconds as its name starts with.

    It runs in the engine process (a test puts it in place of `client.run`), so what it changes is changed there and nowhere else.
    The keep-alive interval is cut to a fifth, as the test cuts the client's thresholds.
    """
    from fableton.engine import process

    read = sf.read

    def slow(path, **kwargs):
        time.sleep(int(Path(path).name.split("-")[0]) / 1000)
        return read(path, **kwargs)

    sf.read = slow
    process.ALIVE_S = 0.1
    process.run(conn, device)


def stand_in_card(trying) -> None:
    """In the engine process: put a stand-in where `sounddevice` is imported from, so that no PortAudio is touched.

    `trying(name)` is called at the start of every try at opening the card, with the device's name: it may take its time, raise, or
    end the process. If it returns, the card opens, and from then on asks for a block every block's length of time, as a sound card
    does, so the engine has a stream to play through.
    """

    class Stream:
        def __init__(self, **settings):
            trying(str(settings["device"]))
            self.callback, self.device, self.active = settings["callback"], 0, False
            self.thread = threading.Thread(target=self.play, daemon=True)

        def start(self):
            self.active = True
            self.thread.start()

        def play(self):
            out = np.zeros((BLOCK, 2), dtype=np.float32)
            while self.active:
                self.callback(out, BLOCK, None, None)
                time.sleep(BLOCK / SR)

        def abort(self):
            self.active = False

        def close(self):
            self.active = False
            if self.thread.is_alive():
                self.thread.join()

    sys.modules["sounddevice"] = types.SimpleNamespace(OutputStream=Stream, query_devices=lambda device, kind: {"name": "Slow Speakers"})


def engine_with_a_slow_card(conn, device) -> None:
    """The engine process with a stand-in sound card that takes its time to open: as many milliseconds as the device's name ends
    with, or, if the name is a path, until there is a file there.

    It runs in the engine process (a test puts it in place of `client.run`).
    """
    from fableton.engine import process

    def slow(name: str) -> None:
        if os.sep in name:
            while not os.path.exists(name):
                time.sleep(0.005)
        else:
            time.sleep(int(name.split("-")[-1]) / 1000)

    stand_in_card(slow)
    process.run(conn, device)


def engine_with_no_card(conn, device) -> None:
    """The engine process with no sound card to be had: every try at opening one takes 0.6 s and fails, and it tries again 0.15 s later.

    It runs in the engine process (a test puts it in place of `client.run`).
    """
    from fableton.engine import process

    def missing(name: str) -> None:
        time.sleep(0.6)
        raise RuntimeError("No such card")

    stand_in_card(missing)
    process.RETRY_S = 0.15
    process.run(conn, device)


def engine_whose_card_ends_it(conn, device) -> None:
    """The engine process with a sound card that takes the whole process down when it is opened, as a driver that crashes does,
    unless there is a file where the device's name says: then it opens.

    It runs in the engine process (a test puts it in place of `client.run`).
    """
    from fableton.engine import process

    def fatal(name: str) -> None:
        if not os.path.exists(name):
            os._exit(3)

    stand_in_card(fatal)
    process.run(conn, device)


def started(engines, tmp_path: Path, **kwargs) -> Engine:
    """An engine process on the null device that is up, with one short loop registered on deck 0."""
    engine = engines(device="null", **kwargs)
    engine.start()
    engine.register(0, 0, [Path(wav(tmp_path / "loop.wav", 4000))], None)
    assert wait_for(lambda: engine.latest().connected)
    return engine


# -- in this process -----------------------------------------------------------


def test_inprocess_engine_reports_state(tmp_path, engines):
    engine = engines(inprocess=True)
    engine.start()
    state = engine.latest()
    assert isinstance(state, EngineState) and (state.connected, state.device, state.reason) == (True, "null", None)
    assert engine.connected is True and engine.bar == BAR
    engine.register(0, 0, [Path(wav(tmp_path / "a.wav", BAR))], 1)
    engine.send("fire", deck=0, scene=0)
    state = engine.latest()  # the state is fresh after every send
    assert state.is_playing is True and state.decks[0].fired_scenes == [0] and state.decks[0].playing_scenes == []
    engine.pump(engine.bar)
    state = engine.latest()
    assert state.decks[0].playing_scenes == [0] and state.decks[0].fired_scenes == [] and state.decks[0].meter == 1.0
    assert (state.connected, state.device) == (True, "null")
    assert state.song_time == pytest.approx(4.0) and (state.tempo, state.tempo_target, state.quantize) == (128.0, 128.0, 4)
    engine.send("nope")
    assert "nope" in engine.latest().reason and engine.latest().connected is True  # a dropped command says why
    engine.send("stop_all")
    assert engine.latest().reason is None


def test_on_change_and_on_meters_callbacks(tmp_path):
    changes, meters = [], []
    engine = Engine(inprocess=True, on_change=changes.append, on_meters=meters.append)
    assert (changes, meters) == ([], [])  # nothing is called before something happens
    engine.start()
    engine.register(0, 0, [Path(wav(tmp_path / "a.wav", 4 * BAR))], 4)
    engine.send("fire", deck=0, scene=0)
    assert changes[-1].is_playing is True and changes[-1].decks[0].fired_scenes == [0]
    engine.pump(BLOCK)
    assert changes[-1] is engine.latest() and changes[-1].decks[0].playing_scenes == [0]
    assert meters[-1] == meters_frame(engine.latest()) and meters[-1]["meters"][0] == 1.0 and meters[-1]["type"] == "meters"
    seen, frames = len(changes), len(meters)
    engine.pump(BLOCK)
    engine.pump(BLOCK)
    assert len(changes) == seen  # only the clock and the meters moved
    assert len(meters) == frames + 2 and meters[-1]["song_time"] > meters[-2]["song_time"]  # the meters go out every time
    engine.send("deck_volume", deck=0, value=0.5)
    assert len(changes) == seen + 1 and changes[-1].decks[0].volume == 0.5
    engine.set_tempo_target(120.0)
    assert len(changes) == seen + 2 and changes[-1].tempo_target == 120.0 and changes[-1].tempo == 128.0
    engine.close()


def test_listen_replaces_the_listeners(engines):
    first, changes, meters = [], [], []
    engine = engines(inprocess=True, on_change=first.append, on_meters=first.append)
    engine.listen(on_change=changes.append, on_meters=meters.append)
    assert (first, changes, meters) == ([], [], [])  # nothing is announced by being listened to
    engine.send("crossfader", value=0.2)
    assert first == [] and [state.crossfader for state in changes] == [0.2]  # the ones it was made with hear no more
    assert meters == [meters_frame(engine.latest())]
    engine.listen(on_change=lambda state: engine.listen(on_meters=meters.append))  # a listener may change who listens: the lock is the engine's own to take again
    engine.send("crossfader", value=0.3)
    engine.send("crossfader", value=0.4)
    assert len(changes) == 1 and len(meters) == 3  # from the second on, only the meters are heard
    engine.listen()
    engine.send("crossfader", value=0.5)
    assert len(meters) == 3 and engine.latest().crossfader == 0.5  # and now nobody is told


def test_settings_round_trip(engines):
    engine = engines(inprocess=True)
    assert engine.settings() == DEFAULTS
    engine.set_tempo_target(126.0)
    engine.send("quantize", beats=8)
    engine.send("crossfader", value=0.2)
    engine.send("deck_volume", deck=2, value=0.5)
    engine.send("deck_volume", deck=6, value=3)  # held to 1, as the mixer holds it
    engine.send("deck_mute", deck=3, on=True)
    engine.send("deck_solo", deck=4, on=True)
    engine.send("stem_mute", deck=5, stem=1, on=True)
    engine.send("quantize", beats=3)  # dropped by the engine, so not a setting
    engine.send("deck_volume", deck=9, value=0.1)
    saved = engine.settings()
    assert (saved["tempo"], saved["quantize"], saved["crossfader"]) == (126.0, 8, 0.2)
    assert [deck["volume"] for deck in saved["decks"]] == [0.85, 0.85, 0.5, 0.85, 0.85, 0.85, 1.0, 0.85]
    assert saved["decks"][3]["muted"] and saved["decks"][4]["soloed"] and saved["decks"][5]["stems_muted"] == [False, True, False, False]
    assert json.loads(json.dumps(saved)) == saved  # it is stored as JSON
    saved["decks"][0]["stems_muted"][0] = True
    assert engine.settings()["decks"][0]["stems_muted"][0] is False  # a copy: changing it changes nothing
    saved = engine.settings()

    fresh = engines(inprocess=True)
    fresh.apply_settings(saved)
    assert fresh.settings() == saved
    state = fresh.latest()
    assert (state.tempo_target, state.tempo, state.quantize, state.crossfader) == (126.0, 126.0, 8, 0.2)
    assert (state.decks[2].volume, state.decks[6].volume) == (0.5, 1.0)
    assert state.decks[3].muted and state.decks[4].soloed and state.decks[5].stems_muted == [False, True, False, False]
    assert fresh.bar == bar_samples(126.0)
    fresh.apply_settings({"crossfader": 0.9})  # part of a saved state is taken as far as it goes
    assert fresh.settings() == {**saved, "crossfader": 0.9}
    fresh.apply_settings({"tempo": 0, "quantize": 3, "crossfader": 0.8})  # and what the engine cannot use is left out
    assert fresh.settings() == {**saved, "crossfader": 0.8} and fresh.latest().tempo == 126.0
    fresh.apply_settings({"decks": None})
    fresh.apply_settings({"decks": ["deck 1", {"volume": 0.3, "stems_muted": "all"}]})  # so is a shape it does not know
    assert [deck["volume"] for deck in fresh.settings()["decks"][:3]] == [0.85, 0.3, 0.5] and fresh.settings()["decks"][1]["stems_muted"] == [False] * 4


def test_applied_settings_have_settled_before_anything_can_be_fired(tmp_path, engines):
    engine = engines(inprocess=True)
    engine.apply_settings({**DEFAULTS, "decks": [{**DEFAULTS["decks"][0], "muted": deck == 0} for deck in range(8)]})
    engine.register(0, 0, [Path(wav(tmp_path / "a.wav", BAR))], 1)
    engine.register(1, 0, [Path(wav(tmp_path / "b.wav", BAR, 0.5))], 1)
    engine.send("fire_scene", scene=0)
    engine.pump(BLOCK)
    state = engine.latest()
    assert state.decks[0].playing_scenes == [0] and state.decks[0].muted is True
    assert state.decks[0].meter == 0.0  # not one sample of the muted deck got out while its gain was still on the way down
    assert state.decks[1].meter == 0.5


def test_register_and_retempo_keep_registered_up_to_date(tmp_path, engines):
    engine = engines(inprocess=True)
    a, b, faster = (Path(wav(tmp_path / name, frames, 0.25)) for name, frames in (("a.wav", BAR), ("b.wav", BAR), ("a2.wav", bar_samples(120.0))))
    engine.register(0, 0, [a, None, None, None], 1)
    engine.register(1, 0, [str(b)], 1)
    assert engine.registered == {(0, 0): ([a, None, None, None], 1), (1, 0): ([b], 1)}
    engine.register(1, 0, [b, b], 1)  # replaced
    engine.register(9, 0, [a], 1)  # dropped by the engine, so not registered
    engine.register(2, 0, [a] * 5, 1)
    assert engine.registered == {(0, 0): ([a, None, None, None], 1), (1, 0): ([b, b], 1)}
    assert "cell" in engine.latest().reason
    engine.send("fire_scene", scene=0)
    engine.pump(BAR)
    assert [deck.playing_scenes for deck in engine.latest().decks[:3]] == [[0], [0], []] and engine.latest().decks[1].meter == 0.5

    engine.set_tempo_target(120.0)  # only what is reported as the target changes
    assert (engine.latest().tempo_target, engine.latest().tempo, engine.bar) == (120.0, 128.0, bar_samples(120.0))
    engine.pump(BAR)
    assert engine.latest().tempo == 128.0 and engine.settings()["tempo"] == 120.0
    for bpm in (5, 1000.0, float("nan"), "fast"):
        with pytest.raises(ValueError, match="20 to 999"):
            engine.set_tempo_target(bpm)
    assert engine.latest().tempo_target == 120.0 and engine.bar == bar_samples(120.0)
    engine.send("cell", deck=3, scene=3, paths=[str(a)], bars=1)  # the same command through `send` is remembered the same way
    assert engine.registered[(3, 3)] == ([a], 1)
    engine.send("cell", deck=4, scene=4, paths=[str(a)])  # no bars: dropped, and not remembered
    assert (4, 4) not in engine.registered and "bars" in engine.latest().reason
    engine.retempo(120.0, {(0, 0): ([faster], 1)})
    assert engine.registered == {(0, 0): ([faster], 1)}  # exactly the cells given
    engine.pump(2 * BAR)
    state = engine.latest()
    assert state.tempo == 120.0 and state.decks[0].playing_scenes == [0]
    assert state.decks[1].playing_scenes == [] and state.decks[1].fired_scenes == [0]  # left out: silent, and waiting for its new loops
    engine.retempo(5.0, {})  # dropped by the engine: nothing is forgotten
    assert engine.registered == {(0, 0): ([faster], 1)} and "tempo" in engine.latest().reason

    engine.register(0, 0, None, None)
    assert engine.registered == {}
    engine.pump(BLOCK)
    assert engine.latest().decks[0].playing_scenes == []


def test_a_closed_inprocess_engine_is_unavailable(tmp_path, engines):
    engine = engines(inprocess=True)
    engine.send("start")
    engine.close()
    engine.close()  # twice is fine
    assert engine.latest().connected is False and engine.connected is False and "engine" in engine.latest().reason
    for call in (
        lambda: engine.send("start"),
        lambda: engine.register(0, 0, [tmp_path / "a.wav"], 1),
        lambda: engine.retempo(120.0, {}),
        lambda: engine.apply_settings(DEFAULTS),
        lambda: engine.pump(BLOCK),
        engine.start,
    ):
        with pytest.raises(EngineUnavailable, match="engine"):
            call()
    assert engine.registered == {} and engine.settings() == DEFAULTS  # reading still works

    other = engines(inprocess=True)
    other.send("quit")  # the same as closing it
    with pytest.raises(EngineUnavailable):
        other.send("start")


def test_inprocess_engine_takes_two_threads_one_at_a_time(monkeypatch, engines):
    inside, overlaps = [], []

    def guarded(method):
        def one_at_a_time(self, *args):
            if inside:
                overlaps.append(method.__name__)
            inside.append(method.__name__)
            time.sleep(0.0005)  # long enough for the other thread to walk in, were the door open
            try:
                return method(self, *args)
            finally:
                inside.pop()

        return one_at_a_time

    for name in ("handle", "render", "snapshot"):
        monkeypatch.setattr(Core, name, guarded(getattr(Core, name)))
    engine = engines(inprocess=True)
    threads = [
        threading.Thread(target=lambda: [engine.pump(64) for _ in range(40)]),
        threading.Thread(target=lambda: [engine.send("crossfader", value=step / 40) for step in range(40)]),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert overlaps == []
    assert engine.latest().crossfader == 39 / 40


def test_list_devices_shape(monkeypatch):
    devices = [
        {"name": "Fake Microphone", "max_output_channels": 0},
        {"name": "Fake Headphones", "max_output_channels": 2},
        {"name": "Fake Speakers", "max_output_channels": 2},
    ]
    calls = []
    fake = types.SimpleNamespace(
        query_devices=lambda: calls.append("list") or devices,
        default=types.SimpleNamespace(device=(0, 2)),  # the default output is device 2
        _terminate=lambda: calls.append("terminate"),
        _initialize=lambda: calls.append("initialize"),
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fake)  # in place of the real module, so no PortAudio is needed
    assert list_devices() == [{"index": 1, "name": "Fake Headphones", "default": False}, {"index": 2, "name": "Fake Speakers", "default": True}]
    assert calls == ["terminate", "initialize", "list"]  # PortAudio is made to look again first: it would not see a card plugged in since it started


def test_an_engine_that_has_not_been_started_is_unavailable(engines):
    engine = engines(device="null")
    assert engine.latest() == EngineState() and engine.pid is None  # not connected: "Audio engine is starting"
    with pytest.raises(EngineUnavailable, match="engine"):
        engine.send("start")
    with pytest.raises(RuntimeError):
        engine.pump(BLOCK)  # only an in-process engine is pumped by hand
    engine.set_tempo_target(100.0)
    assert engine.bar == bar_samples(100.0) and engine.latest().tempo_target == 100.0


# -- with a real engine process ------------------------------------------------


def test_null_device_process_plays(tmp_path, engines):
    frames = []
    engine = engines(device="null", on_meters=frames.append)
    engine.start()
    engine.start()  # twice is once
    engine.register(0, 0, [Path(wav(tmp_path / "loop.wav", 4000))], None)
    engine.send("fire", deck=0, scene=0)  # sent before the process is up: it is waiting when the process starts reading
    assert wait_for(lambda: engine.latest().decks[0].playing_scenes == [0])
    state = engine.latest()
    assert (state.connected, state.device, state.reason, state.is_playing) == (True, "null", None, True)
    assert engine.connected is True and not gone(engine.pid)
    assert engine._link.settled is True  # with no card to try, a process that has reported is as far along as it gets: its end would not be put down to a bad start
    assert wait_for(lambda: engine.latest().decks[0].meter == 1.0 and engine.latest().song_time > state.song_time)  # it runs in real time
    assert frames and frames[-1]["type"] == "meters"
    pid = engine.pid
    engine.close()
    assert gone(pid) and engine.exitcode == 0 and engine.pid is None
    with pytest.raises(EngineUnavailable):
        engine.send("start")


def test_killed_process_comes_back_with_cells_and_settings(tmp_path, engines, caplog):
    changes = []
    engine = started(engines, tmp_path, on_change=changes.append)
    engine.send("deck_volume", deck=2, value=0.5)
    engine.send("quantize", beats=1)
    engine.retempo(124.0, dict(engine.registered))
    engine.set_tempo_target(126.0)  # asked for, but the engine has not been given loops for it yet
    first = engine.pid
    os.kill(first, signal.SIGKILL)  # straight after the sends: what they asked for may not have been reported back yet
    assert wait_for(lambda: engine.latest().connected is False)
    assert "engine" in engine.latest().reason and engine.latest().is_playing is False
    assert wait_for(lambda: engine.latest().connected is True)  # it takes about half a second on a quiet machine
    assert engine.pid not in (None, first) and gone(first) and engine.exitcode is None
    assert wait_for(lambda: engine.latest().decks[2].volume == 0.5 and engine.latest().quantize == 1 and engine.latest().tempo == 124.0)
    assert engine.latest().tempo_target == 126.0  # the new process plays the tempo the registered loops are cut for, not the one still being worked towards
    assert engine.settings()["decks"][2]["volume"] == 0.5 and list(engine.registered) == [(0, 0)]
    engine.send("fire_scene", scene=0)  # the new process knows the cell
    assert wait_for(lambda: engine.latest().decks[0].playing_scenes == [0])
    flips = [state.connected for index, state in enumerate(changes) if index == 0 or state.connected != changes[index - 1].connected]
    assert flips == [True, False, True]  # the listener was told it had gone, and that it was back
    warnings = [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]
    assert len(warnings) == 1 and "exit code -9" in warnings[0]  # and the log says how it ended


def test_send_raises_quickly_when_the_process_is_down(tmp_path, engines):
    engine = started(engines, tmp_path)
    os.kill(engine.pid, signal.SIGKILL)
    killed = time.monotonic()
    while True:
        down = engine.latest().connected is False
        called = time.monotonic()
        try:
            engine.send("crossfader", value=0.5)
        except EngineUnavailable as refused:
            assert "engine" in str(refused)
            break
        finally:
            assert time.monotonic() - called < 0.25  # taken or refused, it never waits for the process
        assert not down  # once the state says the engine is down, nothing more is taken
        assert time.monotonic() - killed < 1.0  # between the kill and the restart it is refused, well inside a second
        time.sleep(0.002)
    assert engine.latest().connected is False and engine.pid is None
    with pytest.raises(EngineUnavailable):
        engine.register(1, 0, [tmp_path / "loop.wav"], None)
    assert list(engine.registered) == [(0, 0)]  # a refused change is not remembered
    assert wait_for(lambda: engine.latest().connected is True)
    engine.send("crossfader", value=0.25)
    assert wait_for(lambda: engine.latest().crossfader == 0.25)


@pytest.mark.parametrize("after", [0.0, 0.38])
def test_closing_while_the_process_is_being_brought_back_leaves_none_behind(tmp_path, engines, after):
    engine = started(engines, tmp_path)
    first = engine.pid
    os.kill(first, signal.SIGKILL)
    time.sleep(after)  # before the watcher has noticed, or about when it starts the new process
    engine.close()
    assert gone(first) and engine.pid is None and engine.latest().connected is False
    with pytest.raises(EngineUnavailable):
        engine.send("start")
    time.sleep(0.5)
    assert not [child for child in multiprocessing.active_children() if child.name == "fableton-engine"]  # and none comes back later


def test_a_listener_that_raises_does_not_stop_the_engine(tmp_path, engines, caplog):
    def listener(state):
        raise RuntimeError("the listener broke")

    engine = started(engines, tmp_path, on_change=listener)
    assert wait_for(lambda: "the listener broke" in caplog.text)  # logged, on the thread that reads the engine's reports, a moment after the state is in
    first = engine.pid
    os.kill(first, signal.SIGKILL)
    assert wait_for(lambda: engine.latest().connected is False)
    assert wait_for(lambda: engine.latest().connected is True and engine.pid != first)  # the threads that watch and restart it are still at work
    engine.send("fire_scene", scene=0)
    assert wait_for(lambda: engine.latest().decks[0].playing_scenes == [0])


def test_unknown_device_reports_a_reason_and_keeps_running(tmp_path, engines):
    engine = engines(device="no-such-device-xyz")
    engine.start()
    assert wait_for(lambda: "no-such-device-xyz" in (engine.latest().reason or ""))
    assert engine.latest().connected is False and engine.connected is False
    pid = engine.pid
    engine.register(0, 0, [Path(wav(tmp_path / "loop.wav", 4000))], None)
    for start in (lambda: engine.send("fire", deck=0, scene=0), lambda: engine.send("fire_scene", scene=0), lambda: engine.send("start")):
        with pytest.raises(EngineUnavailable, match="no-such-device-xyz"):  # nothing can be started with no sound card to play it through, and the caller is told which card
            start()
    engine.send("crossfader", value=0.2)  # but the process is up, and takes every other command
    assert wait_for(lambda: engine.latest().crossfader == 0.2)
    state = engine.latest()
    assert state.is_playing is False and state.decks[0].fired_scenes == [] and state.decks[0].playing_scenes == []
    assert engine.pid == pid and not gone(pid) and state.connected is False and "no-such-device-xyz" in state.reason
    engine.send("quit")
    assert gone(pid) and engine.exitcode == 0  # it ended by itself, not by a signal
    time.sleep(0.5)
    assert engine.pid is None  # and is not brought back
    with pytest.raises(EngineUnavailable):
        engine.send("start")


def test_the_engine_process_ends_when_its_backend_is_killed():
    code = (
        "import time\n"
        "from fableton.engine.client import Engine\n"
        "engine = Engine(device='null')\n"
        "engine.start()\n"
        "while not engine.latest().connected:\n"
        "    time.sleep(0.01)\n"
        "print(engine.pid, flush=True)\n"
        "time.sleep(60)\n"
    )
    backend = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    pid = None
    try:
        ready, _, _ = select.select([backend.stdout], [], [], 20)  # a backend that never gets as far as printing must not hold the test up for ever
        assert ready, "the stand-in backend did not report an engine process"
        pid = int(backend.stdout.readline())
        assert not gone(pid)
        backend.kill()  # no goodbye: the engine has to notice by itself
        backend.wait()
        assert wait_for(lambda: gone(pid))
    finally:
        backend.kill()
        backend.wait()
        backend.stdout.close()
        if pid is not None and not gone(pid):
            os.kill(pid, signal.SIGKILL)  # whatever went wrong above, no engine process outlives the test


def test_a_recording_is_finished_when_the_engine_is_terminated_or_closed(tmp_path, engines):
    engine = started(engines, tmp_path)
    first, second = tmp_path / "first.flac", tmp_path / "second.flac"
    engine.send("fire_scene", scene=0)
    engine.send("record_start", path=str(first))
    assert wait_for(lambda: engine.latest().recording and engine.latest().decks[0].meter > 0)
    time.sleep(0.2)
    pid = engine.pid
    os.kill(pid, signal.SIGTERM)  # told to end by a signal: it finishes the file on its way out
    assert wait_for(lambda: gone(pid))
    info = sf.info(first)
    audio = sf.read(first)[0]
    assert info.format == "FLAC" and info.frames >= 2048 and len(audio) == info.frames and np.abs(audio).max() > 0.9
    assert wait_for(lambda: engine.latest().connected is True and engine.pid not in (None, pid))
    engine.send("record_start", path=str(second))
    assert wait_for(lambda: engine.latest().recording)
    time.sleep(0.2)
    engine.close()  # closed in the middle of a recording
    info = sf.info(second)
    assert info.frames >= 2048 and len(sf.read(second)[0]) == info.frames


def test_a_long_load_is_not_taken_for_a_hang_but_one_read_that_blocks_is(tmp_path, engines, monkeypatch, caplog):
    monkeypatch.setattr(client, "run", engine_on_a_slow_disk)
    changes, frames = [], []
    engine = engines(device="null", on_change=changes.append, on_meters=lambda frame: frames.append((time.monotonic(), frame["song_time"])))
    engine.start()
    engine.register(7, 0, [Path(wav(tmp_path / "0-quick.wav", 4000))], None)
    engine.send("fire", deck=7, scene=0)  # something playing, so that the clock runs through the load
    assert wait_for(lambda: engine.latest().decks[7].playing_scenes == [0])
    pid = engine.pid
    for deck in range(8):
        engine.register(deck, 1, [Path(wav(tmp_path / f"200-{deck}.wav", 4000))], None)  # eight files that take 0.2 s each to read
    monkeypatch.setattr(client, "SILENT_S", 0.8)
    monkeypatch.setattr(client, "HUNG_S", 1.4)
    told = len(changes)
    began = time.monotonic()
    engine.send("fire_scene", scene=1)  # a load of 1.6 s: longer than a silent process is given before it is killed
    while not all(deck.playing_scenes == [1] for deck in engine.latest().decks):
        assert time.monotonic() - began < WAIT
        engine.send("deck_volume", deck=0, value=0.8)  # nothing is refused while it loads
        time.sleep(0.05)
    ended = time.monotonic()
    assert ended - began > client.HUNG_S
    during = [(at, song) for at, song in frames if began <= at <= ended]
    gaps = np.diff([began, *(at for at, _ in during)])
    assert gaps.max() < client.SILENT_S  # states kept coming, one a file: never as far apart as it takes to be thought silent
    songs = [song for at, song in during if began + 0.1 <= at <= began + 1.5]  # the ones sent from inside the load
    assert len(songs) >= 3 and songs == sorted(set(songs))  # each was the mixer as it was then, further on every time: not the last one sent again
    logged = [record for record in caplog.records if record.name == "fableton.engine.client"]
    assert engine.pid == pid and all(state.connected for state in changes[told:]) and not logged  # never doubted, never killed

    monkeypatch.setattr(client, "HUNG_S", 10.0)
    engine.register(0, 2, [Path(wav(tmp_path / "1300-stuck.wav", 4000))], None)  # one read that makes no progress for longer than `SILENT_S`
    engine.send("fire", deck=0, scene=2)
    assert wait_for(lambda: engine.latest().reason == "The audio engine is not responding", 3.0)  # the keep-alive does not hide that
    with pytest.raises(EngineUnavailable, match="not responding"):
        engine.send("deck_volume", deck=0, value=0.7)
    assert wait_for(lambda: engine.latest().connected is True and engine.latest().decks[0].playing_scenes == [2])  # and it is believed again once the read is over
    assert engine.pid == pid and not [record for record in caplog.records if record.name == "fableton.engine.client"]


def test_a_sound_card_that_is_slow_to_open_is_waited_for_not_killed(tmp_path, engines, monkeypatch, caplog):
    monkeypatch.setattr(client, "run", engine_with_a_slow_card)
    changes = []
    engine = engines(device="slow-1500", on_change=changes.append)  # a card that takes 1.5 s to open
    engine.start()
    assert wait_for(lambda: engine.latest().device is not None)  # the process says it is up before it tries the card
    assert engine.latest().connected is False
    pid = engine.pid
    monkeypatch.setattr(client, "SILENT_S", 0.5)  # the open outlasts both of these
    monkeypatch.setattr(client, "HUNG_S", 0.8)
    engine.register(0, 0, [Path(wav(tmp_path / "loop.wav", 4000))], None)  # taken while the card is being opened, as with any engine that has no card
    engine.send("crossfader", value=0.2)
    assert wait_for(lambda: engine.latest().connected is True)
    monkeypatch.setattr(client, "SILENT_S", 3.0)
    monkeypatch.setattr(client, "HUNG_S", 10.0)
    before = [state.reason for state in changes[: [state.connected for state in changes].index(True)]]
    assert "Opening slow-1500" in before and "The audio engine is not responding" not in before  # it showed what the engine said it was doing
    assert engine.pid == pid and not [record for record in caplog.records if record.name == "fableton.engine.client"]  # and never gave up on it
    assert wait_for(lambda: engine.latest().crossfader == 0.2)
    assert (engine.latest().device, engine.latest().reason) == ("Slow Speakers", None)
    engine.send("fire", deck=0, scene=0)
    assert wait_for(lambda: engine.latest().decks[0].playing_scenes == [0])


def test_a_start_is_refused_until_the_sound_card_is_open(tmp_path, engines, monkeypatch):
    monkeypatch.setattr(client, "run", engine_with_a_slow_card)
    here = tmp_path / "card-is-here"  # the stand-in card goes on opening until this file is there
    engine = engines(device=str(here))
    engine.start()
    opening = f"Opening {here}"
    assert wait_for(lambda: engine.latest().reason == opening)
    engine.register(0, 0, [Path(wav(tmp_path / "loop.wav", 4000))], None)  # taken, like every command that starts nothing
    for start in (lambda: engine.send("fire", deck=0, scene=0), lambda: engine.send("fire_scene", scene=0), lambda: engine.send("start")):
        with pytest.raises(EngineUnavailable) as refused:
            start()
        assert str(refused.value) == opening  # with what the engine says it is doing
    link = engine._link
    link.outbox.put({"op": "fire", "deck": 0, "scene": 0})  # past the client, straight onto the pipe: the engine has to drop these itself
    link.outbox.put({"op": "start"})
    engine.send("crossfader", value=0.3)
    assert wait_for(link.outbox.empty)
    time.sleep(0.1)  # all of it is in the pipe, waiting for the open to end
    assert engine.latest().connected is False and engine.latest().reason == opening
    here.touch()  # the card opens
    assert wait_for(lambda: engine.latest().connected is True and engine.latest().crossfader == 0.3)  # the last of what was waiting has been carried out
    state = engine.latest()
    assert (state.is_playing, state.reason, state.device) == (False, None, "Slow Speakers")
    assert state.decks[0].fired_scenes == [] and state.decks[0].playing_scenes == []  # and nothing sent before the card was open has started anything
    time.sleep(0.3)
    assert engine.latest().is_playing is False and engine.latest().decks[0].playing_scenes == []
    engine.send("fire", deck=0, scene=0)  # sent to an open card
    assert wait_for(lambda: engine.latest().decks[0].playing_scenes == [0] and engine.latest().decks[0].meter == 1.0)


def test_the_wait_before_a_restart_grows_until_a_process_gets_through_a_try_at_its_card(tmp_path, engines, monkeypatch):
    ended, waits = [], []

    class Timed(client._Link):
        """Notes how long after one process had been tidied away the next was started."""

        def __init__(self, *args):
            if ended:
                waits.append(time.monotonic() - ended[-1])
            super().__init__(*args)

        def bury(self, kill: bool = False):
            try:
                return super().bury(kill)
            finally:
                ended.append(time.monotonic())

    monkeypatch.setattr(client, "_Link", Timed)
    monkeypatch.setattr(client, "run", engine_whose_card_ends_it)
    safe = tmp_path / "card-is-safe"  # the stand-in card takes the process down with it until this file is there
    engine = engines(device=str(safe))
    engine.start()
    assert wait_for(lambda: len(waits) >= 2)  # two processes have died opening the card, each after saying that it was up and about to
    safe.touch()
    assert wait_for(lambda: engine.latest().connected is True)
    died = len(waits)
    assert all(wait >= 0.9 * min(client.RESTART_MAX_S, client.RESTART_S * 2 ** (count + 1)) for count, wait in enumerate(waits))  # 0.5 s, 1 s, ...: twice as long each time
    pid = engine.pid
    os.kill(pid, signal.SIGKILL)  # this one got through its try at the card, so its end is not one more of those
    assert wait_for(lambda: len(waits) > died)
    assert waits[died] < waits[died - 1]  # it is replaced as quickly as any process that had been running
    assert wait_for(lambda: engine.latest().connected is True and engine.pid not in (None, pid))


def test_a_card_that_stays_missing_does_not_make_the_state_flap(engines, monkeypatch):
    monkeypatch.setattr(client, "run", engine_with_no_card)
    changes = []
    engine = engines(device="Missing Card", on_change=changes.append)
    engine.start()
    failed = "Can't open audio device 'Missing Card': No such card"
    assert wait_for(lambda: engine.latest().reason == failed)
    pid, told = engine.pid, len(changes)
    monkeypatch.setattr(client, "SILENT_S", 0.4)  # each further try keeps the process quiet for longer than this
    time.sleep(2.0)  # two or three more tries, each failing as the first did
    assert len(changes) == told and engine.latest().reason == failed  # nothing to tell: the card is still missing, for the same reason
    assert [state.reason for state in changes] == ["Audio engine is starting", "Opening Missing Card", failed]  # the first try was news, and so was its failing
    assert engine.pid == pid and engine.latest().connected is False  # and no try was taken for a hang, each being marked as an open
    engine.send("crossfader", value=0.1)  # so commands were never refused either
    assert wait_for(lambda: engine.latest().crossfader == 0.1)


def test_the_watcher_waits_out_an_open_and_its_own_pauses_but_not_for_ever(engines):
    engine = engines(device="null")  # never started: the watcher's judgement is asked for by hand, with the times it is to go by
    link = types.SimpleNamespace(up=True, proc=types.SimpleNamespace(is_alive=lambda: True), heard_at=100.0, opening=False, silent=False, heard=True)
    engine._link = link
    try:
        assert engine._judge(link, 100.0 + client.SILENT_S - 0.1, 0.1) == "up" and link.silent is False
        assert engine._judge(link, 100.0 + client.SILENT_S, 0.1) == "up" and link.silent is True  # not responding
        assert engine.latest().reason == "The audio engine is not responding"
        assert engine._judge(link, 100.0 + client.HUNG_S - 0.1, 0.1) == "up"
        assert engine._judge(link, 100.0 + client.HUNG_S, 0.1) == "hung"  # to be killed

        link.silent, link.opening = False, True  # the last thing it said was that it was opening a sound card
        assert engine._judge(link, 100.0 + client.HUNG_S, 0.1) == "up" and link.silent is False
        assert engine._judge(link, 100.0 + client.OPENING_S + client.SILENT_S - 0.1, 0.1) == "up" and link.silent is False  # a minute's grace
        assert engine._judge(link, 100.0 + client.OPENING_S + client.SILENT_S, 0.1) == "up" and link.silent is True  # then as for any other silence
        assert engine._judge(link, 100.0 + client.OPENING_S + client.HUNG_S, 0.1) == "hung"

        link.silent, link.opening = False, False
        assert engine._judge(link, 102.0, 0.1) == "up"  # 2 s of silence so far
        assert engine._judge(link, 103.5, 1.5) == "up" and link.silent is False  # then the watcher itself was stopped for 1.5 s: nothing was being read, so that stretch proves nothing
        assert link.heard_at == 101.5  # it is left out of the count, and the 2 s from before it are kept
        assert engine._judge(link, 104.25, 0.1) == "up" and link.silent is False
        assert engine._judge(link, 104.5, 0.1) == "up" and link.silent is True  # one more second of silence makes three
        link.silent, link.heard_at = False, 110.0
        assert engine._judge(link, 110.5, 1.5) == "up" and link.heard_at == 110.5  # a pause longer than the silence so far takes the count back to nothing, never below it

        link.silent, link.heard_at = False, 100.0  # a backend that is stopped for half of every 2.5 s still finds out that the engine has gone silent, in twice the time
        verdicts = []
        for turn in range(8):
            verdicts.append((engine._judge(link, 101.25 + 2.5 * turn, 0.1), link.silent))  # 1.25 s in which it was looking
            assert engine._judge(link, 102.5 + 2.5 * turn, 1.25) == "up"  # 1.25 s in which it was not
        assert verdicts == [("up", False)] * 2 + [("up", True)] * 5 + [("hung", True)]  # not responding after 3.75 s of looking, to be killed after 10

        link.silent, link.heard, link.heard_at = False, False, 100.0  # a process that has not said anything yet: still starting, as far as anyone knows
        assert engine._judge(link, 100.0 + client.HUNG_S, 0.1) == "up" and link.silent is False
        assert engine._judge(link, 100.0 + client.OPENING_S + client.SILENT_S, 0.1) == "up" and link.silent is True  # but not for ever either
        assert engine._judge(link, 100.0 + client.OPENING_S + client.HUNG_S, 0.1) == "hung"

        link.proc.is_alive = lambda: False
        assert engine._judge(link, 150.0, 0.1) == "down"
        assert engine._judge(None, 150.0, 0.1) == "none"
    finally:
        engine._link = None


def test_a_process_that_goes_silent_is_refused_then_killed_and_brought_back(tmp_path, engines, monkeypatch, caplog):
    changes = []
    engine = started(engines, tmp_path, on_change=changes.append)
    engine.send("crossfader", value=0.3)
    assert wait_for(lambda: engine.latest().crossfader == 0.3)
    first = engine.pid
    try:
        monkeypatch.setattr(client, "SILENT_S", 0.5)
        os.kill(first, signal.SIGSTOP)  # alive, and deaf
        assert wait_for(lambda: engine.latest().connected is False, 3.0)
        state = engine.latest()
        assert state.reason == "The audio engine is not responding" and state.crossfader == 0.3 and engine.pid == first
        for call in (
            lambda: engine.send("crossfader", value=0.9),
            lambda: engine.register(1, 0, [tmp_path / "loop.wav"], None),
            lambda: engine.retempo(120.0, {}),
        ):
            with pytest.raises(EngineUnavailable, match="not responding"):
                call()
        assert list(engine.registered) == [(0, 0)] and engine.settings()["crossfader"] == 0.3  # nothing that was refused is remembered
        monkeypatch.setattr(client, "SILENT_S", 3.0)
        os.kill(first, signal.SIGCONT)  # it wakes up
        assert wait_for(lambda: engine.latest().connected is True)
        assert engine.pid == first and engine.latest().reason is None
        engine.send("crossfader", value=0.6)  # and is sent to again
        assert wait_for(lambda: engine.latest().crossfader == 0.6)
        assert not [record for record in caplog.records if record.levelname == "WARNING"]

        monkeypatch.setattr(client, "HUNG_S", 1.0)
        os.kill(first, signal.SIGSTOP)  # and then stops for good
        assert wait_for(lambda: gone(first))  # the client kills it
        monkeypatch.setattr(client, "HUNG_S", 10.0)  # the next one gets the usual time to start
        assert wait_for(lambda: engine.latest().connected is True and engine.pid not in (None, first))
        assert wait_for(lambda: engine.latest().crossfader == 0.6)  # told what the last one knew
        warnings = [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]
        assert len(warnings) == 1 and "not respond" in warnings[0]
        reasons = [state.reason for state in changes if not state.connected]
        assert "The audio engine is not responding" in reasons and reasons[-1] == "The audio engine stopped; restarting it"
    finally:
        if not gone(first):
            os.kill(first, signal.SIGKILL)  # never leave a stopped process behind
