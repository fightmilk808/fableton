from dataclasses import FrozenInstanceError, asdict, replace

import numpy as np
import pytest

from fableton.engine.mixer import BLOCK, FADE, SR, Loop, Mixer, bar_samples
from fableton.engine.state import DECKS, QUANTIZE_BEATS, SCENES, STEMS, DeckState, EngineState, meters_frame, state_to_json


def stems(audio: np.ndarray, bars: int | None) -> list[Loop | None]:
    """A cell with `audio` as its first stem and the other three absent."""
    return [Loop.make(audio, bars), None, None, None]


def dc(bars: int, bar: int, level: float = 1.0) -> list[Loop | None]:
    """A cell that is one constant, so the gain can be read straight off the output."""
    return stems(np.full((bars * bar, 2), level, dtype=np.float32), bars)


def ramp(n: int) -> np.ndarray:
    """`audio[i] = i / n`: a sample's value says where in the loop it came from."""
    return np.repeat((np.arange(n) / n).astype(np.float32)[:, None], 2, axis=1)


def marked(bars: int, bar: int, at: int, value: float) -> list[Loop | None]:
    """A DC cell with one sample of `value` at loop position `at`, to find each pass of the loop in the output."""
    audio = np.ones((bars * bar, 2), dtype=np.float32)
    audio[at] = value
    return stems(audio, bars)


def deck(m: Mixer, index: int) -> dict:
    return m.snapshot()["decks"][index]


def test_bar_samples():
    assert bar_samples(128.0) == 82688
    assert bar_samples(124.0) == 85355


def test_constants():
    assert (SR, BLOCK, FADE) == (44100, 512, 176)
    assert (DECKS, SCENES) == (8, 8)
    assert STEMS == ("Vocals", "Drums", "Bass", "Other")
    assert QUANTIZE_BEATS == (0, 1, 2, 4, 8, 16, 32)


def test_loop_make_copies_and_fades_both_ends():
    audio = np.ones((1000, 2), dtype=np.float64)
    loop = Loop.make(audio, None)
    assert audio.min() == 1.0  # the caller's array is untouched
    assert loop.bars is None and loop.audio.dtype == np.float32 and loop.audio.shape == (1000, 2)
    assert np.allclose(loop.audio[:FADE, 0], np.arange(FADE) / FADE)
    assert np.allclose(loop.audio[-FADE:, 1], np.arange(FADE)[::-1] / FADE)
    assert (loop.audio[FADE:-FADE] == 1.0).all()
    with pytest.raises(ValueError):
        loop.audio[0] = 1.0  # the samples are as frozen as the dataclass
    with pytest.raises(FrozenInstanceError):
        loop.bars = 8


def test_loop_make_rejects_audio_that_is_empty_or_not_stereo():
    with pytest.raises(ValueError):
        Loop.make(np.zeros((0, 2), dtype=np.float32), None)
    with pytest.raises(ValueError):
        Loop.make(np.zeros(1000, dtype=np.float32), None)


def test_fire_lands_on_the_exact_bar_sample():
    m = Mixer(tempo=128.0, quantize=4)
    m.load((0, 0), dc(bars=8, bar=m.bar))
    m.start()
    m.render(1000)
    m.fire((0, 0))
    out = m.render(2 * m.bar)
    first = 82688 - 1000
    assert not out[:first].any()
    assert out[first, 0] == 0.0 and out[first + 1, 0] > 0.0  # the ramp starts from nothing on that very sample
    assert out[first + 2 * FADE, 0] == pytest.approx(1.0)


def test_same_output_for_any_block_size():
    def performance(block: int | None) -> np.ndarray:
        """A short set with every kind of event in it, rendered `block` samples at a time (None: each stretch in one call)."""
        m = Mixer(tempo=999.0, quantize=4)
        out: list[np.ndarray] = []

        def run(frames: int) -> None:
            step = block or frames
            for done in range(0, frames, step):
                out.append(m.render(min(step, frames - done)))

        m.load((0, 0), stems(ramp(m.bar), 1))
        m.load((0, 1), dc(bars=1, bar=m.bar, level=0.5))
        m.load((1, 0), stems(ramp(5_000), None))
        m.fire((0, 0))
        m.fire((1, 0))
        run(512 * 30)  # into bar 1: both loops have wrapped, the short one three times
        m.fire((0, 1))  # replaces (0, 0) on bar 2
        m.fire((2, 3))  # not loaded yet
        run(512 * 20)
        m.load((2, 3), dc(bars=4, bar=m.bar))  # late start
        m.set_quantize(0)
        m.fire((0, 0))  # at once
        run(512 * 3)
        m.set_quantize(1)
        m.stop(1)  # on the next beat
        run(512 * 10)
        m.unload((2, 3))  # fades out now
        run(512 * 2)
        m.stop_transport()
        run(512)  # the stop's fade-out, then silence
        m.start()  # (0, 0) again, from the top
        run(512 * 25)
        m.stop_all()
        run(512 * 30)
        return np.concatenate(out)

    whole = performance(None)
    assert whole.shape == (512 * 121, 2) and np.abs(whole).max() > 0.9
    for block in (512, 64, 177, 333, 5000):
        assert np.array_equal(performance(block), whole)


def test_quantize_off_starts_on_the_next_sample():
    m = Mixer(tempo=128.0, quantize=4)
    m.set_quantize(0)
    m.load((0, 0), dc(bars=8, bar=m.bar))
    m.start()
    assert not m.render(1000).any()
    m.fire((0, 0))
    out = m.render(1000)
    assert out[1, 0] > 0.0
    assert out[2 * FADE, 0] == pytest.approx(1.0)
    assert m.snapshot()["quantize"] == 0


def test_set_quantize_takes_only_the_listed_beats():
    m = Mixer(tempo=128.0, quantize=4)
    for beats in QUANTIZE_BEATS:
        m.set_quantize(beats)
        assert m.snapshot()["quantize"] == beats
    with pytest.raises(ValueError):
        m.set_quantize(3)
    with pytest.raises(ValueError):
        Mixer(tempo=128.0, quantize=-4)


@pytest.mark.parametrize(("tempo", "beats", "k"), [(128.0, 1, 1), (128.0, 2, 1), (128.0, 32, 1), (124.0, 1, 3), (124.0, 2, 5), (124.0, 8, 2)])
def test_boundaries_are_rounded_from_the_transport_start(tempo, beats, k):
    # at 124 the bar is 85355 samples and a beat is 21338.75: each boundary is rounded on its own, so they never drift
    m = Mixer(tempo=tempo, quantize=beats)
    m.load((0, 0), dc(bars=1, bar=m.bar))
    m.start()
    boundary = round(k * m.bar * beats / 4)
    m.render(boundary - 500)  # past boundary k - 1
    m.fire((0, 0))
    out = m.render(1000)
    assert not out[:501].any()  # the launch ramp starts from nothing on sample 500, the boundary
    assert out[501, 0] > 0.0


def test_one_scene_per_deck():
    m = Mixer(tempo=128.0, quantize=4)
    m.load((0, 0), dc(bars=8, bar=m.bar))
    m.load((0, 1), dc(bars=8, bar=m.bar, level=0.5))
    m.fire((0, 0))
    m.render(1000)
    m.fire((0, 1))
    assert deck(m, 0)["playing_scenes"] == [0] and deck(m, 0)["fired_scenes"] == [1]
    out = m.render(m.bar - 1000)  # up to the bar line, not onto it
    assert out[-1, 0] == pytest.approx(1.0)
    assert deck(m, 0)["playing_scenes"] == [0] and deck(m, 0)["fired_scenes"] == [1]
    out = m.render(1000)
    assert deck(m, 0)["playing_scenes"] == [1] and deck(m, 0)["fired_scenes"] == []
    assert 0.5 < out[FADE // 2, 0] < 1.0  # scene 0 fading out under scene 1 fading in
    assert np.allclose(out[2 * FADE :], 0.5)  # only scene 1 is left


def test_fire_starts_a_stopped_transport():
    m = Mixer(tempo=128.0, quantize=4)
    m.load((0, 0), dc(bars=8, bar=m.bar))
    assert m.snapshot()["is_playing"] is False
    assert not m.render(1000).any() and m.snapshot()["song_time"] == 0.0  # a stopped clock does not move
    m.fire((0, 0))
    assert m.snapshot()["is_playing"] is True
    out = m.render(1000)
    assert out[2 * FADE, 0] == pytest.approx(1.0)  # launched on sample 0, not a bar later
    assert m.snapshot()["song_time"] == pytest.approx(1000 * 4 / m.bar)


def test_stop_transport_rearms_and_start_plays_from_the_top():
    m = Mixer(tempo=128.0, quantize=4)
    audio = ramp(8 * m.bar)
    m.load((0, 0), stems(audio, 8))
    m.fire((0, 0))
    assert m.render(30_000).any()
    m.stop_transport()
    snap = m.snapshot()
    assert snap["is_playing"] is False and snap["song_time"] == 0.0
    assert snap["decks"][0]["playing_scenes"] == [] and snap["decks"][0]["fired_scenes"] == [0]
    assert not m.render(1000)[FADE:].any()  # silent once the 4 ms fade-out has run
    assert m.snapshot()["song_time"] == 0.0
    m.start()
    out = m.render(3000)
    assert np.array_equal(out[2 * FADE :], audio[2 * FADE : 3000])
    assert deck(m, 0)["playing_scenes"] == [0] and deck(m, 0)["fired_scenes"] == []
    assert m.snapshot()["song_time"] == pytest.approx(3000 * 4 / m.bar)  # counted from the new start


def test_stop_transport_fades_the_output_out():
    m = Mixer(tempo=128.0, quantize=4)
    m.load((0, 0), dc(bars=8, bar=m.bar))
    m.fire((0, 0))
    before = m.render(1000)
    m.stop_transport()
    assert m.snapshot()["is_playing"] is False and m.snapshot()["song_time"] == 0.0  # at once, not after the fade
    out = m.render(1000)
    assert out[0, 0] == before[-1, 0] == 1.0  # it carries on from the level it was at
    steps = np.abs(np.diff(np.concatenate([before[-1:], out])[:, 0]))
    assert steps.max() <= 1 / FADE + 1e-6  # no step bigger than one step of a ramp
    assert np.allclose(out[:FADE, 0], 1 - np.arange(FADE) / FADE)
    assert not out[FADE:].any()  # exactly silent from FADE samples on
    assert m.snapshot()["song_time"] == 0.0  # the stopped clock stays on zero while the fade plays out


@pytest.mark.parametrize("block", [1, 64, 177])
def test_stop_fade_is_the_same_for_any_block_size(block):
    def stops(step: int) -> np.ndarray:
        m = Mixer(tempo=128.0, quantize=4)
        out: list[np.ndarray] = []

        def run(frames: int) -> None:
            out.extend(m.render(min(step, frames - done)) for done in range(0, frames, step))

        m.load((0, 0), stems(ramp(8 * m.bar), 8))
        m.load((3, 1), dc(bars=8, bar=m.bar, level=0.5))
        m.fire((0, 0))
        m.fire((3, 1))
        m.render(30_000)
        m.stop_transport()
        run(400)  # the whole fade, with the transport stopped
        m.start()
        run(300)
        m.stop_transport()
        run(50)  # the start of a second fade
        m.start()
        run(400)  # the rest of it, under the armed cells coming back in
        return np.concatenate(out)

    whole = stops(400)
    assert whole[:FADE].any() and not whole[FADE:400].any()
    assert np.array_equal(stops(block), whole)


@pytest.mark.parametrize("restart", ["start", "fire"])
def test_restart_during_the_stop_fade_leaves_the_tail_alone(restart):
    m = Mixer(tempo=128.0, quantize=4)
    flat = [Loop(np.ones((8 * m.bar, 2), dtype=np.float32), 8), None, None, None]  # no baked fade: any ramp is the mixer's
    m.load((0, 0), flat)
    m.load((1, 0), flat)
    m.fire((0, 0))
    m.render(1000)
    m.stop_transport()
    head = m.render(50)  # 50 samples into the fade
    if restart == "start":
        m.start()  # deck 0's armed cell comes back in while its old voice is still fading
    else:
        m.fire((1, 0))  # the same, and deck 1 launches beside it
    out = m.render(1000)
    k = np.arange(1000)
    tail = np.clip(1 - (50 + k) / FADE, 0, None)  # the old voice finishes the ramp it was on: not cut, not started again
    back = np.minimum(k / FADE, 1)  # each launch ramps up from the top
    assert np.allclose(head[:, 0], 1 - np.arange(50) / FADE)
    assert np.allclose(out[:, 0], tail + back * (1 if restart == "start" else 2))
    assert m.snapshot()["is_playing"] is True and m.snapshot()["song_time"] == pytest.approx(1000 * 4 / m.bar)


def test_stop_transport_keeps_what_each_deck_was_about_to_do():
    m = Mixer(tempo=128.0, quantize=4)
    m.load((0, 0), dc(bars=8, bar=m.bar))
    m.load((0, 1), dc(bars=8, bar=m.bar, level=0.5))
    m.load((1, 0), dc(bars=8, bar=m.bar))
    m.fire((0, 0))
    m.fire((1, 0))
    m.render(1000)
    m.fire((0, 1))  # deck 0 was about to change scene
    m.stop(1)  # deck 1 was about to stop
    m.stop_transport()
    assert deck(m, 0)["fired_scenes"] == [1]
    assert deck(m, 1)["fired_scenes"] == []
    assert m.in_use() == {(0, 1)}
    m.start()
    assert m.render(1000)[2 * FADE, 0] == pytest.approx(0.5)  # scene 1 alone, from the first sample and not a bar later


def test_stop_transport_lets_a_fade_that_was_under_way_finish():
    m = Mixer(tempo=128.0, quantize=0)
    m.load((0, 0), dc(bars=8, bar=m.bar))
    m.fire((0, 0))
    m.render(1000)
    m.stop(0)
    before = m.render(10)  # ten samples into the deck's own fade-out
    m.stop_transport()
    out = m.render(1000)
    assert np.allclose(np.concatenate([before, out])[:FADE, 0], 1 - np.arange(FADE) / FADE)  # one ramp: not cut, not started again
    assert not out[FADE - 10 :].any()
    m.start()
    assert not m.render(1000).any()  # nothing was armed, and the fade does not come back with the clock
    assert m.in_use() == set()


def test_start_and_fire_leave_other_pending_launches_alone():
    m = Mixer(tempo=128.0, quantize=4)
    m.load((0, 0), dc(bars=8, bar=m.bar))
    m.load((1, 0), dc(bars=8, bar=m.bar))
    m.start()
    m.render(1000)
    m.fire((0, 0))
    m.start()  # already running
    m.fire((1, 0))
    out = m.render(m.bar)
    first = m.bar - 1000
    assert not out[: first + 1].any()  # both still land on the bar line
    assert out[first + 2 * FADE, 0] == pytest.approx(2.0)
    assert m.snapshot()["song_time"] == pytest.approx((m.bar + 1000) * 4 / m.bar)  # and the clock was not reset


def test_fire_on_a_stopped_transport_also_launches_the_armed_cells():
    m = Mixer(tempo=128.0, quantize=4)
    m.load((0, 0), dc(bars=8, bar=m.bar))
    m.load((1, 0), dc(bars=8, bar=m.bar, level=0.5))
    m.fire((0, 0))
    m.render(1000)
    m.stop_transport()
    m.fire((1, 0))
    assert m.render(1000)[2 * FADE, 0] == pytest.approx(1.5)
    assert deck(m, 0)["playing_scenes"] == [0] and deck(m, 1)["playing_scenes"] == [0]


def test_stop_all_waits_for_the_boundary():
    m = Mixer(tempo=128.0, quantize=4)
    for d in (0, 5):
        m.load((d, 0), dc(bars=8, bar=m.bar))
        m.fire((d, 0))
    m.render(1000)
    m.stop_all()
    out = m.render(m.bar - 1000)
    assert (out == 2.0).all()  # both decks at full level right up to the bar line
    assert deck(m, 0)["playing_scenes"] == [0] and deck(m, 5)["playing_scenes"] == [0]
    out = m.render(1000)
    assert out[0, 0] == 2.0 and (np.diff(out[: FADE + 1, 0]) < 0).all()
    assert not out[FADE:].any()
    assert deck(m, 0)["playing_scenes"] == [] and deck(m, 5)["playing_scenes"] == []
    assert m.in_use() == set()


def test_stop_drops_a_fire_that_has_not_started():
    m = Mixer(tempo=128.0, quantize=4)
    m.load((0, 0), dc(bars=8, bar=m.bar))
    m.start()
    m.render(1000)
    m.fire((0, 0))
    assert deck(m, 0)["fired_scenes"] == [0]
    m.stop(0)
    assert deck(m, 0)["fired_scenes"] == [] and m.in_use() == set()
    assert not m.render(2 * m.bar).any()


def test_stop_on_a_playing_deck_also_drops_its_fired_scene():
    m = Mixer(tempo=128.0, quantize=4)
    m.load((0, 0), dc(bars=8, bar=m.bar))
    m.load((0, 1), dc(bars=8, bar=m.bar, level=0.5))
    m.fire((0, 0))
    m.render(1000)
    m.fire((0, 1))
    m.stop(0)
    assert deck(m, 0)["playing_scenes"] == [0] and deck(m, 0)["fired_scenes"] == []
    out = m.render(m.bar)
    assert (out[: m.bar - 1000] == 1.0).all() and not out[m.bar - 1000 + FADE :].any()
    assert m.in_use() == set()


def test_fire_takes_over_from_a_pending_stop():
    m = Mixer(tempo=128.0, quantize=4)
    m.load((0, 0), dc(bars=8, bar=m.bar))
    m.load((0, 1), dc(bars=8, bar=m.bar, level=0.5))
    m.fire((0, 0))
    m.render(1000)
    m.stop(0)
    m.fire((0, 1))  # changed their mind before the bar line
    m.render(m.bar)
    assert deck(m, 0)["playing_scenes"] == [1]
    assert (m.render(2 * m.bar) == 0.5).all()  # scene 1 came in on the bar line and nothing stops it afterwards
    assert deck(m, 0)["playing_scenes"] == [1]


def test_fire_on_a_playing_cell_relaunches_from_the_top():
    m = Mixer(tempo=128.0, quantize=4)
    audio = ramp(8 * m.bar)
    m.load((0, 0), stems(audio, 8))
    m.fire((0, 0))
    m.render(1000)
    m.fire((0, 0))
    assert deck(m, 0)["playing_scenes"] == [0] and deck(m, 0)["fired_scenes"] == [0]
    out = m.render(m.bar - 1000 + 3000)
    line = m.bar - 1000
    assert out[line - 1, 0] == audio[m.bar - 1, 0]  # carried on right up to the bar line
    assert np.array_equal(out[line + 2 * FADE :], audio[2 * FADE : 3000])  # then back at the top
    assert deck(m, 0)["playing_scenes"] == [0] and deck(m, 0)["fired_scenes"] == []


def test_late_load_starts_in_phase():
    m = Mixer(tempo=128.0, quantize=4)
    m.start()
    m.render(1000)
    m.fire((0, 0))  # nothing loaded for it yet
    assert not m.render(m.bar - 1000 + 5000).any()  # 5000 samples past its boundary
    assert deck(m, 0)["playing_scenes"] == [] and deck(m, 0)["fired_scenes"] == [0]
    audio = ramp(8 * m.bar)
    m.load((0, 0), stems(audio, 8))
    out = m.render(10_000)
    assert out[0, 0] == 0.0 and out[1, 0] > 0.0  # it fades in from the first sample after the load
    at = np.arange(2 * FADE, 10_000)
    assert np.array_equal(out[at], audio[(5000 + at) % len(audio)])
    assert deck(m, 0)["playing_scenes"] == [0] and deck(m, 0)["fired_scenes"] == []


def test_a_late_cell_replaces_the_playing_one_only_when_it_arrives():
    m = Mixer(tempo=128.0, quantize=4)
    m.load((0, 0), dc(bars=8, bar=m.bar))
    m.fire((0, 0))
    m.render(1000)
    m.fire((0, 1))  # nothing loaded for it yet
    out = m.render(m.bar + 4000)  # across the bar line it should have launched on
    assert (out == 1.0).all()  # scene 0 keeps sounding: the deck never drops out
    assert deck(m, 0)["playing_scenes"] == [0] and deck(m, 0)["fired_scenes"] == [1]
    m.load((0, 1), dc(bars=8, bar=m.bar, level=0.5))
    out = m.render(1000)
    assert out[0, 0] == 1.0 and np.allclose(out[2 * FADE :], 0.5)
    assert deck(m, 0)["playing_scenes"] == [1] and deck(m, 0)["fired_scenes"] == []


def test_unload_fades_a_playing_cell_out_at_once():
    m = Mixer(tempo=128.0, quantize=4)
    m.load((0, 0), dc(bars=8, bar=m.bar))
    m.fire((0, 0))
    m.render(1000)
    m.unload((0, 0))
    assert deck(m, 0)["playing_scenes"] == [] and m.in_use() == set()
    out = m.render(1000)
    assert out[0, 0] == 1.0 and (np.diff(out[: FADE + 1, 0]) < 0).all()
    assert not out[FADE:].any()
    m.fire((0, 0))  # its audio is gone: it waits for a load
    assert not m.render(2 * m.bar).any()


def test_unload_drops_a_fired_or_armed_cell():
    m = Mixer(tempo=128.0, quantize=4)
    m.load((0, 0), dc(bars=8, bar=m.bar))
    m.load((1, 0), dc(bars=8, bar=m.bar))
    m.fire((1, 0))
    m.render(1000)
    m.fire((0, 0))
    m.unload((0, 0))  # fired, not started
    assert deck(m, 0)["fired_scenes"] == []
    m.stop_transport()
    assert m.in_use() == {(1, 0)}
    m.unload((1, 0))  # armed
    assert deck(m, 1)["fired_scenes"] == [] and m.in_use() == set()


def test_launch_stop_and_late_start_are_linear_ramps():
    m = Mixer(tempo=128.0, quantize=0)
    flat = [Loop(np.ones((8 * m.bar, 2), dtype=np.float32), 8), None, None, None]  # no baked fade: any ramp is the mixer's
    up = np.arange(FADE, dtype=np.float32) / FADE
    m.load((0, 0), flat)
    m.fire((0, 0))
    out = m.render(1000)
    assert np.allclose(out[:FADE, 0], up) and (out[FADE:] == 1.0).all()
    m.stop(0)
    out = m.render(1000)
    assert np.allclose(out[:FADE, 0], 1 - up) and not out[FADE:].any()
    m.fire((1, 0))
    m.render(1000)
    m.load((1, 0), flat)
    out = m.render(1000)
    assert np.allclose(out[:FADE, 0], up) and (out[FADE:] == 1.0).all()


def test_two_loops_stay_aligned_for_1000_bars():
    m = Mixer(tempo=999.0, quantize=4)
    bar = m.bar
    assert bar == 10595
    m.load((0, 0), marked(bars=1, bar=bar, at=1000, value=3.0))
    m.load((1, 0), marked(bars=1, bar=bar, at=2000, value=5.0))
    m.fire((0, 0))
    chunks = [m.render(2 * bar + 500)[:, 0]]
    m.fire((1, 0))  # inside bar 2, so it lands on bar 3
    total = 1000 * bar
    while (done := sum(map(len, chunks))) < total:
        chunks.append(m.render(min(65536, total - done))[:, 0])
    left = np.concatenate(chunks)
    first = np.flatnonzero(np.isin(left, (3.0, 4.0)))  # deck 0's marker, alone and then over deck 1's DC
    second = np.flatnonzero(left == 6.0)  # deck 1's marker over deck 0's DC
    assert np.array_equal(first, 1000 + bar * np.arange(1000))
    assert np.array_equal(second, 2000 + bar * np.arange(3, 1000))


def test_four_and_sixteen_bar_loops_wrap_on_bar_lines():
    m = Mixer(tempo=999.0, quantize=4)
    bar = m.bar
    m.load((0, 0), marked(bars=4, bar=bar, at=1000, value=3.0))
    m.load((1, 0), marked(bars=16, bar=bar, at=1000, value=5.0))
    m.fire((0, 0))
    m.fire((1, 0))
    left = m.render(33 * bar)[:, 0]
    marks = np.flatnonzero(left > 2.5)
    assert np.array_equal(marks, 1000 + 4 * bar * np.arange(9))  # the 4-bar loop comes round every 4 bars
    assert left[marks].tolist() == [8.0, 4.0, 4.0, 4.0, 8.0, 4.0, 4.0, 4.0, 8.0]  # and the 16-bar loop every 16, on the same lines


def test_no_grid_loop_wraps_at_its_own_length():
    m = Mixer(tempo=128.0, quantize=4)
    loop = Loop.make(ramp(50_000), None)
    m.load((0, 0), [loop, None, None, None])
    m.fire((0, 0))
    out = m.render(120_000)
    at = np.arange(FADE, 120_000)  # past the launch ramp
    assert np.array_equal(out[at], loop.audio[at % 50_000])


def test_stems_of_a_cell_are_summed():
    m = Mixer(tempo=128.0, quantize=4)
    loops = dc(bars=8, bar=m.bar, level=0.25)
    m.load((0, 0), [loops[0], None, loops[0], loops[0]])
    m.fire((0, 0))
    assert m.render(1000)[2 * FADE, 0] == pytest.approx(0.75)


def test_in_use_lists_playing_fired_and_armed_cells():
    m = Mixer(tempo=128.0, quantize=4)
    m.load((0, 0), dc(bars=8, bar=m.bar))
    m.load((1, 2), dc(bars=8, bar=m.bar))
    assert m.in_use() == set()  # in memory is not in use
    m.fire((0, 0))
    m.render(1000)
    m.fire((1, 2))
    m.fire((2, 5))  # no audio for it yet
    assert m.in_use() == {(0, 0), (1, 2), (2, 5)}  # one playing, two fired
    m.stop(2)
    m.render(m.bar)
    assert m.in_use() == {(0, 0), (1, 2)}  # both playing
    m.stop_transport()
    assert m.in_use() == {(0, 0), (1, 2)}  # both armed
    m.stop_all()
    assert m.in_use() == set()


def test_snapshot_keys_and_defaults():
    m = Mixer(tempo=124.0, quantize=8)
    snap = m.snapshot()
    assert snap == {"tempo": 124.0, "is_playing": False, "song_time": 0.0, "quantize": 8, "crossfader": 0.5, "decks": [asdict(DeckState())] * 8}
    assert replace(EngineState(), **{**snap, "decks": [DeckState(**d) for d in snap["decks"]]}).tempo == 124.0  # the keys are the state's field names


def test_state_json_shapes():
    quiet = {"volume": 0.85, "muted": False, "soloed": False, "stems_muted": [False] * 4, "meter": 0.0, "playing_scenes": [], "fired_scenes": []}
    assert state_to_json(EngineState()) == {
        "type": "engine",
        "state": {
            "connected": False,
            "reason": "Audio engine is starting",
            "device": None,
            "tempo": 128.0,
            "tempo_target": 128.0,
            "is_playing": False,
            "song_time": 0.0,
            "quantize": 4,
            "crossfader": 0.5,
            "recording": False,
            "last_recording": None,
            "underruns": 0,
            "decks": [quiet] * 8,
        },
    }
    state = replace(EngineState(), tempo=124.0, is_playing=True, song_time=7.5, decks=[DeckState(meter=d / 10) for d in range(DECKS)])
    assert meters_frame(state) == {"type": "meters", "meters": [d / 10 for d in range(8)], "song_time": 7.5, "is_playing": True, "tempo": 124.0}
    with pytest.raises(FrozenInstanceError):
        state.tempo = 1.0
    with pytest.raises(FrozenInstanceError):
        state.decks[0].volume = 1.0
