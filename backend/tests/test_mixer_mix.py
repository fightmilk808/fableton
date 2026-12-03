"""The mixer's gains, meters, bar-line swaps and tempo switches. The grid and launching are in `test_mixer.py`."""

import random
from dataclasses import asdict

import numpy as np
import pytest

from fableton.engine.mixer import BLOCK, FADE, Loop, Mixer, bar_samples, crossfade_gains, fader_gain
from fableton.engine.state import DECKS, QUANTIZE_BEATS, DeckState
from tests.test_mixer import dc, deck, marked, ramp, stems

OLD, NEW = bar_samples(128.0), bar_samples(120.0)  # 82688 and 88200 samples a bar


def flat(bars: int, bar: int, level: float = 1.0) -> list[Loop | None]:
    """A DC cell with no fade baked into its ends, so every ramp in the output is the mixer's."""
    return [Loop(np.full((bars * bar, 2), level, dtype=np.float32), bars), None, None, None]


def sounding(levels: dict[int, float]) -> Mixer:
    """A mixer at 128 with a 16-bar DC cell of each level playing on each deck, past its launch ramp."""
    m = Mixer(tempo=128.0, quantize=4)
    for index, level in levels.items():
        m.load((index, 0), dc(bars=16, bar=m.bar, level=level))
        m.fire((index, 0))
    m.render(1000)
    return m


def settled(m: Mixer) -> np.ndarray:
    """The output once a gain change has finished its ramp."""
    m.render(BLOCK)
    return m.render(100)


def meters(m: Mixer) -> list[float]:
    return [d["meter"] for d in m.snapshot()["decks"]]


def test_fader_law():
    assert fader_gain(0.85) == pytest.approx(1.0)
    assert fader_gain(1.0) == pytest.approx(10 ** (6 / 20))
    assert fader_gain(0.4) == pytest.approx(10 ** (-18 / 20))
    assert fader_gain(0.2) == pytest.approx(10 ** (-18 / 20) / 2)
    assert fader_gain(0.0) == 0.0


def test_crossfade_gains():
    assert crossfade_gains(0.5) == (1.0, 1.0)
    assert crossfade_gains(0.0) == (1.0, 0.0)
    assert crossfade_gains(1.0) == (0.0, 1.0)
    assert crossfade_gains(0.75) == (0.5, 1.0)


def test_crossfader_sides():
    m = sounding({0: 0.125, 3: 0.25, 4: 0.5, 7: 1.0})
    assert (m.render(100) == 1.875).all()  # the centre: both sides at full level
    m.set_crossfader(1.0)
    assert m.snapshot()["crossfader"] == 1.0  # the setting, at once
    assert (settled(m) == 1.5).all()  # decks 0 and 3 are silent; 4 and 7 are untouched
    m.set_crossfader(0.0)
    assert (settled(m) == 0.375).all()
    m.set_crossfader(0.75)
    assert (settled(m) == 0.375 / 2 + 1.5).all()  # side A half way down, side B still full
    m.set_crossfader(0.5)
    assert (settled(m) == 1.875).all()


def test_stem_mute_silences_one_stem_only():
    m = Mixer(tempo=128.0, quantize=4)
    cell = [Loop.make(np.full((16 * m.bar, 2), level, dtype=np.float32), 16) for level in (0.125, 0.25, 0.5, 1.0)]
    m.load((0, 0), cell)
    m.load((1, 0), cell)
    m.fire((0, 0))
    m.fire((1, 0))
    m.render(1000)
    m.set_stem_mute(0, 1, True)
    assert deck(m, 0)["stems_muted"] == [False, True, False, False] and deck(m, 1)["stems_muted"] == [False] * 4
    assert (settled(m) == 1.625 + 1.875).all()  # deck 0 without its 0.25 stem; the same stem on deck 1 is untouched
    m.set_stem_mute(0, 3, True)
    assert (settled(m) == 0.625 + 1.875).all()
    m.set_stem_mute(0, 1, False)
    m.set_stem_mute(0, 3, False)
    assert deck(m, 0)["stems_muted"] == [False] * 4
    assert (settled(m) == 3.75).all()


def test_deck_mute_and_solo():
    m = sounding({0: 1.0, 1: 0.5, 2: 0.25})
    m.set_deck_solo(1, True)
    assert deck(m, 1)["soloed"] is True and deck(m, 0)["soloed"] is False
    assert (settled(m) == 0.5).all()  # decks 0 and 2 are silent
    m.set_deck_solo(2, True)
    assert (settled(m) == 0.75).all()  # two solos: both are heard
    m.set_deck_solo(1, False)
    m.set_deck_solo(2, False)
    assert (settled(m) == 1.75).all()  # unsolo restores the rest
    m.set_deck_mute(0, True)
    assert deck(m, 0)["muted"] is True
    assert (settled(m) == 0.75).all()
    m.set_deck_mute(0, False)
    assert (settled(m) == 1.75).all()


@pytest.mark.parametrize("first", ["mute", "solo"])
def test_solo_beats_mute(first):
    m = sounding({0: 1.0, 1: 0.5, 2: 0.25})
    if first == "mute":
        m.set_deck_mute(0, True)
        assert (settled(m) == 0.75).all()  # muted with nothing soloed: silent
        m.set_deck_solo(0, True)
    else:
        m.set_deck_solo(0, True)
        assert (settled(m) == 1.0).all()
        m.set_deck_mute(0, True)
    assert deck(m, 0)["muted"] is True and deck(m, 0)["soloed"] is True
    assert (settled(m) == 1.0).all()  # a soloed deck is heard though it is muted, and the others are silent
    m.set_deck_mute(1, True)
    assert (settled(m) == 1.0).all()  # a deck that is not soloed is silent, muted or not
    m.set_stem_mute(0, 0, True)
    assert not settled(m).any()  # a stem mute is not a deck mute: solo does not lift it
    m.set_stem_mute(0, 0, False)
    m.set_deck_solo(0, False)
    assert (settled(m) == 0.25).all()  # with no solo left the mutes are back: decks 0 and 1 are silent
    assert deck(m, 0)["muted"] is True and deck(m, 0)["soloed"] is False
    m.set_deck_mute(0, False)
    assert (settled(m) == 1.25).all()


def test_deck_volume_follows_the_fader_law():
    m = sounding({0: 1.0})
    for value, gain in [(1.0, 10 ** (6 / 20)), (0.4, 10 ** (-18 / 20)), (0.2, 10 ** (-18 / 20) / 2), (0.0, 0.0), (0.85, 1.0)]:
        m.set_deck_volume(0, value)
        assert deck(m, 0)["volume"] == value
        assert settled(m) == pytest.approx(gain)


def test_gain_changes_ramp_without_a_step():
    m = sounding({0: 1.0, 5: 1.0})
    out = [m.render(100)]

    def run(frames: int) -> None:
        out.append(m.render(frames))

    m.set_deck_mute(0, True)
    run(1000)  # all the way down
    m.set_deck_mute(0, False)
    run(200)
    m.set_deck_mute(0, True)  # changed again before the ramp was done
    run(100)
    m.set_deck_mute(0, False)
    run(1000)
    assert out[1][-1, 0] == 1.0 and out[-1][-1, 0] == 2.0  # deck 0 really went away and came back
    for change in (
        lambda on: m.set_stem_mute(0, 0, on),
        lambda on: m.set_deck_solo(2, on),  # a deck with nothing on it: both of the others go
        lambda on: m.set_deck_volume(0, 0.0 if on else 1.0),  # silence to +6 dB: the biggest move a fader has
        lambda on: m.set_crossfader(1.0 if on else 0.0),  # both sides move at once
    ):
        for on in (True, False, True):
            change(on)
            run(337)  # not a whole ramp: the next change starts part of the way through this one
        run(1000)  # all the way
        change(False)
        run(1000)
    whole = np.concatenate(out)[:, 0]
    assert whole.min() == 0.0 and whole.max() > 2.9  # from nothing to both decks with one of them at +6 dB
    assert np.abs(np.diff(whole)).max() < 0.01


@pytest.mark.parametrize("block", [1, 64, 177, 512, 2000])
def test_a_gain_ramp_is_512_samples_whatever_the_block_size(block):
    m = sounding({0: 1.0})
    m.set_deck_mute(0, True)
    out = np.concatenate([m.render(min(block, 2000 - done)) for done in range(0, 2000, block)])[:, 0]
    assert np.array_equal(out[:BLOCK], 1 - np.arange(BLOCK, dtype=np.float32) / BLOCK)  # a straight line from the first sample after the change
    assert not out[BLOCK:].any()


def test_a_second_change_starts_from_where_the_ramp_had_got_to():
    m = sounding({0: 1.0})
    m.set_deck_mute(0, True)
    down = m.render(100)[:, 0]
    m.set_deck_mute(0, True)  # told the same thing again: the ramp carries on, it does not start over
    m.set_deck_volume(0, 0.85)
    down = np.concatenate([down, m.render(100)[:, 0]])
    assert np.array_equal(down, 1 - np.arange(200, dtype=np.float32) / BLOCK)
    m.set_deck_mute(0, False)
    up = m.render(1000)[:, 0]
    level = 1 - 200 / BLOCK
    assert np.allclose(up[:BLOCK], level + (1 - level) * np.arange(BLOCK) / BLOCK)  # from where it was, and a whole ramp long
    assert (up[BLOCK:] == 1.0).all()
    m.set_deck_volume(0, 0.85)  # no change: nothing starts
    m.set_deck_mute(0, False)
    assert (m.render(100) == 1.0).all()


def test_meter_is_post_fader_peak_and_resets_on_read():
    m = Mixer(tempo=128.0, quantize=4)
    m.load((0, 0), marked(bars=16, bar=m.bar, at=5000, value=-3.0))  # DC of 1.0 with one sample of -3.0
    m.load((5, 0), dc(bars=16, bar=m.bar, level=0.5))
    m.fire((0, 0))
    m.fire((5, 0))
    assert meters(m) == [0.0] * 8
    m.render(1000)
    assert meters(m) == [1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0]
    m.render(8000)  # past the -3.0
    assert meters(m)[0] == 3.0  # the peak since the last read, whichever way it points, not the level now
    assert meters(m) == [0.0] * 8  # reading it reset it, and nothing has been rendered since
    m.render(100)
    assert meters(m)[0] == 1.0
    m.set_deck_volume(0, 1.0)
    settled(m)
    m.snapshot()
    m.render(100)
    assert meters(m)[0] == pytest.approx(10 ** (6 / 20))  # after the fader
    m.set_crossfader(1.0)
    assert (settled(m) == 0.5).all()  # deck 0 is on side A: not in the output any more
    m.snapshot()
    m.render(100)
    assert meters(m) == pytest.approx([10 ** (6 / 20), 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0])  # but its meter is before the crossfader
    m.set_deck_solo(5, True)
    settled(m)
    m.snapshot()
    m.render(100)
    assert meters(m) == [0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0]  # and after the solo
    m.set_deck_solo(5, False)
    m.set_deck_mute(5, True)
    settled(m)
    m.snapshot()
    m.render(100)
    assert meters(m) == pytest.approx([10 ** (6 / 20), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # and after the mute


def test_snapshot_reports_the_mix_settings():
    m = Mixer(tempo=128.0, quantize=4)
    m.set_deck_volume(2, 0.5)
    m.set_deck_mute(3, True)
    m.set_deck_solo(4, True)
    m.set_stem_mute(5, 2, True)
    m.set_crossfader(0.2)
    snap = m.snapshot()
    assert snap["crossfader"] == 0.2
    assert snap["decks"][2] == asdict(DeckState(volume=0.5))
    assert snap["decks"][3] == asdict(DeckState(muted=True))
    assert snap["decks"][4] == asdict(DeckState(soloed=True))
    assert snap["decks"][5] == asdict(DeckState(stems_muted=[False, False, True, False]))
    assert snap["decks"][0] == snap["decks"][7] == asdict(DeckState())
    m.set_deck_volume(2, 1.7)  # volume and crossfader are held to 0..1
    m.set_crossfader(-3.0)
    assert deck(m, 2)["volume"] == 1.0 and m.snapshot()["crossfader"] == 0.0
    m.set_deck_volume(2, -1.0)
    m.set_crossfader(9.0)
    assert deck(m, 2)["volume"] == 0.0 and m.snapshot()["crossfader"] == 1.0


@pytest.mark.parametrize("quantize", [4, 0, 1, 32])
def test_load_on_a_playing_cell_swaps_on_the_bar_line_in_phase(quantize):
    m = Mixer(tempo=128.0, quantize=4)
    was, now = Loop.make(ramp(8 * OLD), 8), Loop.make(1 - ramp(8 * OLD), 8)
    m.load((0, 0), [was, None, None, None])
    m.fire((0, 0))
    m.render(100_000)  # inside bar 1, and not on a beat
    m.set_quantize(quantize)  # a swap waits for the bar line, whatever launches wait for
    cell = [now, None, None, None]
    m.load((0, 0), cell)
    cell[0] = None  # the mixer keeps its own list
    assert deck(m, 0)["playing_scenes"] == [0] and deck(m, 0)["fired_scenes"] == []  # a swap is not a launch
    out = m.render(2 * OLD - 100_000 + 5000)
    line = 2 * OLD - 100_000  # bar 2
    k = (np.arange(FADE) / FADE)[:, None]
    assert np.array_equal(out[:line], was.audio[100_000 : 2 * OLD])  # the old audio right up to the bar line
    assert np.allclose(out[line : line + FADE], was.audio[2 * OLD : 2 * OLD + FADE] * (1 - k) + now.audio[2 * OLD : 2 * OLD + FADE] * k)
    assert np.array_equal(out[line + FADE :], now.audio[2 * OLD + FADE : 2 * OLD + 5000])  # the new audio, where the old would have been
    assert deck(m, 0)["playing_scenes"] == [0] and deck(m, 0)["fired_scenes"] == []


def test_a_swap_carries_on_the_position_of_a_cell_launched_off_the_bar():
    m = Mixer(tempo=128.0, quantize=1)
    beat = OLD // 4
    was, now = Loop.make(ramp(OLD), 1), Loop.make(1 - ramp(OLD), 1)
    m.load((0, 0), [was, None, None, None])
    m.start()
    m.render(2 * beat + 100)
    m.fire((0, 0))  # lands on beat 3
    m.render(beat - 100 + 500)  # 500 samples into the loop
    m.load((0, 0), [now, None, None, None])
    out = m.render(beat - 500 + 2 * OLD)
    line = beat - 500  # bar 1, a beat after the launch
    at = np.arange(FADE, 2 * OLD)
    assert np.array_equal(out[:line], was.audio[500:beat])
    assert np.array_equal(out[line + at], now.audio[(beat + at) % OLD])  # a beat into the loop on the bar line, and wrapping on beat 3 as before


def test_a_cell_with_every_stem_muted_still_swaps_on_the_bar_line():
    m = Mixer(tempo=128.0, quantize=4)
    m.load((0, 0), dc(bars=8, bar=OLD))
    m.fire((0, 0))
    for stem in range(4):
        m.set_stem_mute(0, stem, True)
    m.set_deck_mute(0, True)
    m.render(100_000)
    now = Loop.make(ramp(8 * OLD), 8)
    m.load((0, 0), [now, None, None, None])  # it is playing, though nobody can hear it: this is not a late start
    assert not m.render(OLD).any()  # across bar 2
    for stem in range(4):
        m.set_stem_mute(0, stem, False)
    m.set_deck_mute(0, False)
    m.render(BLOCK)
    done = 100_000 + OLD + BLOCK
    assert np.array_equal(m.render(1000), now.audio[done : done + 1000])  # the new audio, at the place the old had reached


def test_a_swap_is_dropped_when_the_cell_stops_before_the_bar_line():
    m = Mixer(tempo=128.0, quantize=1)
    m.load((0, 0), flat(8, OLD))
    m.fire((0, 0))
    m.render(1000)
    m.load((0, 0), flat(8, OLD, level=0.5))
    m.stop(0)  # on beat 1, before the bar line the swap is waiting for
    out = m.render(2 * OLD)
    beat = OLD // 4 - 1000
    assert (out[:beat] == 1.0).all() and not out[beat + FADE :].any()  # nothing comes in on the bar line
    assert m.in_use() == set()
    m.fire((0, 0))
    m.render(OLD)
    assert (m.render(1000) == 0.5).all()  # the next launch has the new audio


def test_a_relaunch_on_the_bar_line_of_a_swap_is_one_crossfade():
    m = Mixer(tempo=128.0, quantize=4)
    m.load((0, 0), flat(8, OLD))
    m.fire((0, 0))
    m.render(1000)
    m.load((0, 0), flat(8, OLD, level=0.5))  # swaps on bar 1
    m.fire((0, 0))  # and starts again from the top on bar 1
    out = m.render(OLD)
    line, k = OLD - 1000, np.arange(FADE) / FADE
    assert (out[:line] == 1.0).all()
    assert np.allclose(out[line : line + FADE, 0], (1 - k) + 0.5 * k)  # the old voice out and the new one in: no third voice in between
    assert (out[line + FADE :] == 0.5).all()


def test_loading_another_cell_of_the_deck_swaps_nothing():
    m = Mixer(tempo=128.0, quantize=4)
    m.load((0, 0), flat(8, OLD))
    m.fire((0, 0))
    m.render(1000)
    m.load((0, 1), flat(8, OLD, level=0.5))  # scene 1 is not the one that is sounding
    assert (m.render(2 * OLD) == 1.0).all()
    assert deck(m, 0)["playing_scenes"] == [0]


def test_a_swap_and_a_later_launch_in_one_render_happen_in_order():
    m = Mixer(tempo=128.0, quantize=4)
    m.load((0, 0), flat(8, OLD))
    m.load((0, 1), flat(8, OLD, level=0.25))
    m.fire((0, 0))
    m.render(1000)
    m.load((0, 0), flat(8, OLD, level=0.5))  # swaps on bar 1
    m.set_quantize(8)
    m.fire((0, 1))  # launches on bar 2
    out = m.render(3 * OLD)[:, 0]
    assert (out[: OLD - 1000] == 1.0).all()
    assert (out[OLD - 1000 + FADE : 2 * OLD - 1000] == 0.5).all()  # bar 1 to bar 2 is the swapped audio
    assert (out[2 * OLD - 1000 + FADE :] == 0.25).all()


def test_retempo_switches_on_the_bar_line_and_maps_position():
    m = Mixer(tempo=128.0, quantize=4)
    was, now = Loop.make(ramp(8 * OLD), 8), Loop.make(ramp(8 * NEW), 8)
    m.load((0, 0), [was, None, None, None])
    m.fire((0, 0))
    m.render(100_000)  # inside bar 1
    given = {(0, 0): [now, None, None, None]}
    m.retempo(120.0, given)
    given[(0, 0)][0] = None  # the mixer keeps its own copy of what it was given
    given.clear()
    assert m.snapshot()["tempo"] == 128.0 and m.bar == OLD  # nothing changes until the bar line
    out = m.render(2 * OLD - 100_000 + 10_000)
    line = 2 * OLD - 100_000  # bar 2
    k = (np.arange(FADE) / FADE)[:, None]
    assert np.array_equal(out[:line], was.audio[100_000 : 2 * OLD])  # the old loop right up to the bar line
    assert np.allclose(out[line : line + FADE], was.audio[2 * OLD : 2 * OLD + FADE] * (1 - k) + now.audio[2 * NEW : 2 * NEW + FADE] * k)
    assert np.array_equal(out[line + FADE :], now.audio[2 * NEW + FADE : 2 * NEW + 10_000])  # the new loop, two bars in as the old one was
    assert m.snapshot()["tempo"] == pytest.approx(120.0, abs=0.001) and m.bar == NEW
    assert deck(m, 0)["playing_scenes"] == [0] and deck(m, 0)["fired_scenes"] == []


def test_snapshot_reports_the_tempo_asked_for():
    m = Mixer(tempo=127.3, quantize=4)  # the grid rounds this to 127.3007...
    assert m.snapshot()["tempo"] == 127.3
    m.retempo(123.45, {})
    assert m.snapshot()["tempo"] == 123.45 and m.bar == bar_samples(123.45)


def test_retempo_is_immediate_when_stopped():
    m = Mixer(tempo=128.0, quantize=4)
    m.load((0, 0), dc(bars=8, bar=OLD))
    now = Loop.make(ramp(8 * NEW), 8)
    m.retempo(120.0, {(0, 0): [now, None, None, None]})
    assert m.snapshot()["tempo"] == 120.0 and m.bar == NEW  # at once: there is no bar line to wait for
    m.fire((0, 0))
    assert np.array_equal(m.render(3000)[2 * FADE :], now.audio[2 * FADE : 3000])
    m.stop_transport()
    back = Loop.make(ramp(8 * OLD), 8)
    m.retempo(128.0, {(0, 0): [back, None, None, None]})
    assert m.snapshot()["tempo"] == 128.0 and m.bar == OLD
    assert deck(m, 0)["fired_scenes"] == [0]  # the armed cell stays armed
    m.render(1000)  # the stop's fade plays out
    m.start()
    assert np.array_equal(m.render(3000)[2 * FADE :], back.audio[2 * FADE : 3000])
    assert m.snapshot()["song_time"] == pytest.approx(3000 * 4 / OLD)


def test_retempo_unloads_cells_it_was_not_given():
    m = Mixer(tempo=128.0, quantize=4)
    m.load((0, 0), dc(bars=16, bar=OLD, level=0.5))
    m.load((1, 0), flat(8, OLD))
    m.load((2, 0), stems(np.full((200_000, 2), 0.25, dtype=np.float32), None))  # no grid
    m.load((3, 3), dc(bars=8, bar=OLD))  # in memory, not playing
    for index in range(3):
        m.fire((index, 0))
    m.render(1000)
    m.retempo(120.0, {(0, 0): dc(bars=16, bar=NEW, level=0.5)})
    assert (m.render(OLD - 1000) == 1.75).all()  # all three right up to the bar line
    assert m.in_use() == {(0, 0), (1, 0), (2, 0)}
    out = m.render(2000)[:, 0]
    assert np.allclose(out[:FADE], 0.5 + 1.25 * (1 - np.arange(FADE) / FADE))  # the two it was not given fade out from the bar line
    assert np.allclose(out[FADE:], 0.5)  # the one it was given carries on
    assert deck(m, 0)["playing_scenes"] == [0] and deck(m, 0)["fired_scenes"] == []
    for index in (1, 2):  # gridded or not, a cell that stopped for want of audio is not forgotten: it is fired, as any cell with no audio in memory
        assert deck(m, index)["playing_scenes"] == [] and deck(m, index)["fired_scenes"] == [0]
    assert m.in_use() == {(0, 0), (1, 0), (2, 0)}
    m.fire((3, 3))
    assert np.allclose(m.render(2 * NEW), 0.5)  # all the old audio is gone, played or not: they wait for a load
    assert deck(m, 1)["fired_scenes"] == [0] and deck(m, 3)["fired_scenes"] == [3]


@pytest.mark.parametrize(("tempo", "to", "beats"), [(128.0, 120.0, 4), (124.0, 127.0, 1)])
def test_a_playing_cell_retempo_was_not_given_stays_fired_and_comes_back_in_phase(tempo, to, beats):
    old, new = bar_samples(tempo), bar_samples(to)
    was, now = Loop.make(ramp(4 * old), 4), Loop.make(ramp(4 * new), 4)
    begun, line = old // 2 + 100, 3 * old  # where the fire is made, and the switch on bar 3

    def played(given: bool) -> tuple[Mixer, np.ndarray]:
        m = Mixer(tempo=tempo, quantize=beats)
        m.load((0, 0), [was, None, None, None])
        m.start()
        m.render(begun)
        m.fire((0, 0))  # lands on bar 1, or on beat 3 when the grid is one beat
        m.render(2 * old)
        m.retempo(to, {(0, 0): [now, None, None, None]} if given else {})
        return m, m.render(line - (begun + 2 * old) + 5000)  # to 5000 samples past the switch

    (carried, ref), (m, out) = played(given=True), played(given=False)
    first = line - (begun + 2 * old)
    assert np.array_equal(out[:first], ref[:first]) and out[first - 1, 0] > 0.0
    assert not out[first + FADE :].any()  # it stops sounding on the bar line, as it has no audio for the new tempo
    assert deck(m, 0)["playing_scenes"] == [] and deck(m, 0)["fired_scenes"] == [0] and m.in_use() == {(0, 0)}
    m.load((0, 0), [now, None, None, None])
    late, ref = m.render(new), carried.render(new)
    assert late[0, 0] == 0.0 and late[1, 0] > 0.0
    assert np.array_equal(late[2 * FADE :], ref[2 * FADE :])  # exactly where the cell would be had retempo been given it
    top = old if beats == 4 else round(3 * old / 4)
    pos = round((line - top) % (4 * old) * (4 * new) / (4 * old))  # the same mapping, worked out here: over two bars in, not the top
    at = np.arange(2 * FADE, new)
    assert pos > 2 * new - 1 and np.array_equal(late[at], now.audio[(pos + 5000 + at) % (4 * new)])
    assert deck(m, 0)["playing_scenes"] == [0] and deck(m, 0)["fired_scenes"] == []


def test_a_no_grid_cell_retempo_was_not_given_comes_back_where_it_would_have_been():
    m = Mixer(tempo=128.0, quantize=4)
    loop = Loop.make(ramp(50_000), None)
    m.load((0, 0), [loop, None, None, None])
    m.fire((0, 0))
    m.render(1000)
    m.retempo(120.0, {})
    assert not m.render(OLD + 4000)[OLD - 1000 + FADE :].any()  # it stops on bar 1
    assert deck(m, 0)["playing_scenes"] == [] and deck(m, 0)["fired_scenes"] == [0] and m.in_use() == {(0, 0)}
    m.load((0, 0), [loop, None, None, None])
    at = np.arange(2 * FADE, 60_000)
    assert np.array_equal(m.render(60_000)[at], loop.audio[(OLD + 5000 + at) % 50_000])  # a loop with no grid was not moved by the switch: it is where it would have been


def test_an_armed_cell_retempo_was_not_given_stays_armed():
    m = Mixer(tempo=128.0, quantize=4)
    m.load((0, 0), flat(8, OLD))
    m.fire((0, 0))
    m.render(1000)
    m.stop_transport()
    m.retempo(120.0, {})  # at once, as the transport is stopped
    assert m.snapshot()["tempo"] == 120.0 and deck(m, 0)["fired_scenes"] == [0] and m.in_use() == {(0, 0)}
    m.render(1000)
    m.start()
    assert not m.render(5000).any()  # it has no audio for the new tempo yet
    m.load((0, 0), [Loop.make(ramp(8 * NEW), 8), None, None, None])
    out = m.render(3000)
    assert out[0, 0] == 0.0 and out[2 * FADE, 0] == np.float32((5000 + 2 * FADE) / (8 * NEW))  # late, and 5000 samples in: it was to start from the top with the transport


@pytest.mark.parametrize("quantize", [4, 8])
def test_a_stop_pending_at_the_switch_wins_over_staying_fired(quantize):
    m = Mixer(tempo=128.0, quantize=quantize)
    m.load((0, 0), flat(8, OLD))
    m.fire((0, 0))
    m.render(1000)
    m.stop(0)  # on bar 1 where the switch is, or on bar 2 after it
    m.retempo(120.0, {})
    out = m.render(OLD + 3 * NEW)
    assert (out[: OLD - 1000] == 1.0).all() and not out[OLD - 1000 + FADE :].any()
    assert deck(m, 0)["fired_scenes"] == [] and m.in_use() == set()  # it was on its way out: dropped, not kept
    m.load((0, 0), flat(8, NEW))
    assert not m.render(2 * NEW).any()


def test_a_launch_pending_at_the_switch_is_what_the_deck_keeps():
    m = Mixer(tempo=128.0, quantize=8)
    m.load((0, 0), flat(8, OLD))
    m.fire((0, 0))
    m.render(1000)
    m.fire((0, 1))  # for bar 2; the deck was about to leave scene 0
    m.retempo(120.0, {})  # on bar 1, and scene 0 is not given
    assert not m.render(OLD + 5000)[OLD - 1000 + FADE :].any()
    assert deck(m, 0)["playing_scenes"] == [] and deck(m, 0)["fired_scenes"] == [1]  # one thing pending for a deck: the launch it already had
    m.load((0, 0), flat(8, NEW))
    m.load((0, 1), flat(8, NEW, level=0.5))
    out = m.render(NEW)[:, 0]
    first = OLD + NEW - (OLD + 6000)  # bar 2
    assert not out[: first + 1].any() and out[first + 1] > 0.0 and (out[first + FADE :] == 0.5).all()  # scene 1 on its bar line; scene 0 does not come back


def test_a_fired_cell_retempo_was_not_given_waits_for_its_audio():
    m = Mixer(tempo=128.0, quantize=8)
    m.load((0, 0), dc(bars=8, bar=OLD))
    m.start()
    m.render(1000)
    m.fire((0, 0))  # for bar 2
    m.retempo(120.0, {})  # switches on bar 1, and forgets the cell's audio
    assert not m.render(3 * OLD).any()
    assert deck(m, 0)["fired_scenes"] == [0] and m.in_use() == {(0, 0)}  # still fired, as any cell with no audio in memory
    m.load((0, 0), dc(bars=8, bar=NEW))
    assert m.render(1000)[2 * FADE, 0] == pytest.approx(1.0)
    assert deck(m, 0)["playing_scenes"] == [0]


def test_song_time_is_continuous_across_a_switch():
    m = Mixer(tempo=128.0, quantize=4)
    m.start()
    m.render(1000)
    m.retempo(120.0, {})
    m.render(OLD - 1002)
    times = [m.snapshot()["song_time"]]
    for _ in range(4):
        m.render(1)
        times.append(m.snapshot()["song_time"])
    assert times[2] == 4.0  # the bar line
    assert np.diff(times) == pytest.approx([4 / OLD, 4 / OLD, 4 / NEW, 4 / NEW], abs=1e-12)  # no jump: only the rate changes
    m.render(NEW - 2 + NEW // 2)
    assert m.snapshot()["song_time"] == pytest.approx(10.0, abs=1e-9)
    m.retempo(128.0, {})  # and again, from a clock whose zero is no longer the transport start
    m.render(NEW // 2 + OLD // 4)  # half a bar at 120 to the switch on bar 3, then a beat at 128
    assert m.snapshot()["song_time"] == pytest.approx(13.0, abs=1e-9)


def test_retempo_on_a_bar_line_switches_on_that_sample():
    m = Mixer(tempo=128.0, quantize=4)
    m.load((0, 0), flat(8, OLD))
    m.fire((0, 0))
    m.render(OLD)  # the next sample is bar 1
    m.retempo(120.0, {(0, 0): flat(8, NEW, level=0.5)})
    assert m.snapshot()["tempo"] == 128.0
    out = m.render(1000)[:, 0]
    assert out[0] == 1.0 and np.allclose(out[:FADE], 1 - 0.5 * np.arange(FADE) / FADE) and (out[FADE:] == 0.5).all()
    assert m.snapshot()["tempo"] == 120.0 and m.snapshot()["song_time"] == pytest.approx(4 + 1000 * 4 / NEW)


@pytest.mark.parametrize(("tempo", "to"), [(128.0, 120.0), (124.0, 128.0), (124.0, 127.0)])
def test_off_bar_cell_stays_in_phase_after_a_switch(tempo, to):
    # at 124 a beat is 21338.75 samples and at 127 it is 20834.75: neither grid has a whole number of samples to a beat
    m = Mixer(tempo=tempo, quantize=1)
    old, new = m.bar, bar_samples(to)
    m.load((0, 0), [None, None, Loop.make(ramp(old), 1), None])
    m.start()
    m.render(old // 2 + 100)
    m.fire((0, 0))  # lands on beat 3
    top = round(3 * old / 4)
    m.render(top - (old // 2 + 100) + 1000)  # 1000 samples into the loop
    fresh = Loop.make(ramp(new), 1)
    m.retempo(to, {(0, 0): [None, fresh, None, None]})  # switches on bar 1, a beat into the loop
    out = m.render(old - top - 1000 + 3 * new)
    line = old - top - 1000
    pos = round((old - top) * new / old)
    assert pos == round(new / 4)  # a beat into the new loop, to the sample
    at = np.arange(FADE, 3 * new)
    assert np.array_equal(out[line + at], fresh.audio[(pos + at) % new])  # and every wrap after it is on beat 3 of a bar


@pytest.mark.parametrize("fired", ["before the switch", "after the switch"])
def test_eight_bar_boundary_survives_a_switch(fired):
    m = Mixer(tempo=128.0, quantize=4)
    m.load((0, 0), dc(bars=16, bar=OLD))
    m.load((1, 0), dc(bars=8, bar=OLD, level=0.5))
    m.fire((0, 0))
    m.render(2 * OLD + 1000)  # inside bar 2
    m.retempo(120.0, {(0, 0): dc(bars=16, bar=NEW), (1, 0): dc(bars=8, bar=NEW, level=0.5)})  # switches on bar 3
    m.set_quantize(32)
    if fired == "before the switch":
        m.fire((1, 0))  # placed on the old grid, 8 bars of 82688 from the start
    m.render(OLD - 1000 + 5000)
    assert m.snapshot()["tempo"] == 120.0
    if fired == "after the switch":
        m.fire((1, 0))
    line = 3 * OLD + 5 * NEW  # bar 8: three bars at 128, then five at 120
    assert line == 689_064
    first = line - (3 * OLD + 5000)
    out = m.render(first + 1000)[:, 0]
    assert (out[: first + 1] == 1.0).all()  # deck 0 alone, up to and on the bar line: the launch ramp starts from nothing there
    assert out[first + 1] > 1.0
    assert out[first + 2 * FADE] == pytest.approx(1.5)
    assert m.snapshot()["song_time"] == pytest.approx(32 + 1000 * 4 / NEW)


def test_a_stop_waiting_across_a_switch_lands_on_the_same_bar():
    m = Mixer(tempo=128.0, quantize=8)
    m.load((0, 0), flat(16, OLD))
    m.fire((0, 0))
    m.render(1000)
    m.stop(0)  # for bar 2: 2 * 82688 on the old grid
    m.retempo(120.0, {(0, 0): flat(16, NEW)})  # switches on bar 1
    m.render(OLD - 1000 + 5000)
    line = NEW - 5000  # bar 2 is now a bar of 88200 after the switch
    out = m.render(line + 1000)[:, 0]
    assert (out[: line + 1] == 1.0).all() and out[line + 1] < 1.0
    assert not out[line + FADE :].any()
    assert m.in_use() == set()


def test_a_cell_waiting_for_its_audio_across_a_switch_starts_in_phase():
    m = Mixer(tempo=124.0, quantize=1)
    old, new = m.bar, bar_samples(127.0)
    m.start()
    m.render(old // 2 + 100)
    m.fire((0, 0))  # for beat 3; nothing is loaded for it
    top = round(3 * old / 4)
    m.retempo(127.0, {})
    m.render(old - (old // 2 + 100) + 5000)  # 5000 past the switch on bar 1
    assert m.snapshot()["tempo"] == 127.0 and deck(m, 0)["fired_scenes"] == [0]
    audio = Loop.make(ramp(new), 1)
    m.load((0, 0), [audio, None, None, None])
    out = m.render(2 * new)
    beat = round((old - top) * new / old)
    assert beat == round(new / 4)  # its boundary is a beat before the switch on the new grid too
    at = np.arange(2 * FADE, 2 * new)
    assert out[0, 0] == 0.0 and out[1, 0] > 0.0
    assert np.array_equal(out[at], audio.audio[(beat + 5000 + at) % new])


def test_a_launch_on_the_bar_line_of_a_switch_is_one_crossfade():
    m = Mixer(tempo=128.0, quantize=4)
    m.load((0, 0), flat(8, OLD))
    m.load((1, 0), flat(8, OLD))
    m.fire((0, 0))
    m.fire((1, 0))
    m.render(1000)
    m.retempo(120.0, {(0, 0): flat(8, NEW, level=0.5), (0, 1): flat(8, NEW, level=0.25), (1, 0): flat(8, NEW, level=0.5)})
    m.fire((0, 1))  # bar 1, where the switch is
    m.stop(1)  # the same bar line
    out = m.render(OLD)[:, 0]
    line, k = OLD - 1000, np.arange(FADE) / FADE
    assert (out[:line] == 2.0).all()
    assert np.allclose(out[line : line + FADE], 2 * (1 - k) + 0.25 * k)  # the old voices out and the fired one in: the switch's own voices never sound
    assert (out[line + FADE :] == 0.25).all()
    assert deck(m, 0)["playing_scenes"] == [1] and deck(m, 1)["playing_scenes"] == []


@pytest.mark.parametrize("first", ["load", "retempo"])
def test_a_switch_wins_over_a_swap_on_the_same_bar_line(first):
    m = Mixer(tempo=128.0, quantize=4)
    m.load((0, 0), flat(8, OLD))
    m.fire((0, 0))
    m.render(1000)
    if first == "load":
        m.load((0, 0), flat(8, OLD, level=0.5))  # a swap for bar 1
    m.retempo(120.0, {(0, 0): flat(8, NEW, level=0.25)})  # a switch on bar 1
    if first == "retempo":
        m.load((0, 0), flat(8, OLD, level=0.5))
    out = m.render(OLD)[:, 0]
    line, k = OLD - 1000, np.arange(FADE) / FADE
    assert (out[:line] == 1.0).all()
    assert np.allclose(out[line : line + FADE], (1 - k) + 0.25 * k)  # straight to the loops cut for the new tempo
    assert (out[line + FADE :] == 0.25).all()


def test_a_switch_comes_before_a_late_start_on_its_sample():
    m = Mixer(tempo=128.0, quantize=4)
    m.start()
    m.render(1000)
    m.set_quantize(0)
    m.fire((0, 0))  # nothing is loaded for it
    m.retempo(120.0, {})
    m.render(OLD - 1000)  # the next sample is bar 1, where the switch is
    m.load((0, 0), dc(bars=8, bar=OLD))  # too late: this audio is for the tempo that ends here
    assert m.render(0).shape == (0, 2) and deck(m, 0)["fired_scenes"] == [0]  # an empty render launches nothing
    assert not m.render(1000).any()
    assert m.snapshot()["tempo"] == 120.0
    assert deck(m, 0)["fired_scenes"] == [0] and deck(m, 0)["playing_scenes"] == []  # it is still waiting, for audio at the new tempo
    m.load((0, 0), dc(bars=8, bar=NEW))
    assert m.render(1000)[2 * FADE, 0] == pytest.approx(1.0)


def test_a_gridded_cell_given_a_loop_with_no_grid_carries_its_position_on():
    m = Mixer(tempo=128.0, quantize=4)
    whole = Loop.make(ramp(50_000), None)
    m.load((0, 0), dc(bars=8, bar=OLD))
    m.fire((0, 0))
    m.render(1000)
    m.retempo(120.0, {(0, 0): [whole, None, None, None]})  # nothing to map the position onto
    out = m.render(OLD + 2000)
    at = np.arange(OLD - 1000 + FADE, OLD + 2000)
    assert np.array_equal(out[at], whole.audio[(1000 + at) % 50_000])  # as a swap would: counted from the same launch


def test_no_grid_loop_ignores_retempo():
    m = Mixer(tempo=128.0, quantize=4)
    loop = Loop.make(ramp(50_000), None)  # not a whole number of bars on either grid
    m.load((0, 0), [loop, None, None, None])
    m.fire((0, 0))
    m.render(1000)
    m.retempo(120.0, {(0, 0): [Loop.make(ramp(50_000), None), None, None, None]})  # the same file, read again
    out = m.render(3 * OLD)  # across the switch on bar 1
    assert np.array_equal(out, loop.audio[(1000 + np.arange(3 * OLD)) % 50_000])  # not a sample moved, on the bar line or after it
    assert m.snapshot()["tempo"] == 120.0 and deck(m, 0)["playing_scenes"] == [0]


def test_a_second_retempo_replaces_the_first():
    m = Mixer(tempo=128.0, quantize=4)
    third = bar_samples(100.0)
    m.load((0, 0), dc(bars=8, bar=OLD))
    m.fire((0, 0))
    m.render(1000)
    m.retempo(120.0, {(0, 0): dc(bars=8, bar=NEW)})
    m.render(1000)
    m.retempo(100.0, {(0, 0): dc(bars=8, bar=third, level=0.5)})
    out = m.render(OLD)
    assert m.snapshot()["tempo"] == 100.0 and m.bar == third
    assert (out[: OLD - 2000] == 1.0).all() and (out[OLD - 2000 + FADE :] == 0.5).all()  # one switch, on the same bar line, to the second one's loops
    with pytest.raises(ValueError):
        m.load((1, 0), dc(bars=8, bar=NEW))  # the first one's grid never came
    assert m.render(2 * third)[-1, 0] == 0.5  # and nothing switches again


def test_stop_transport_makes_a_waiting_switch_happen_at_once():
    m = Mixer(tempo=128.0, quantize=4)
    now = Loop.make(ramp(8 * NEW), 8)
    m.load((0, 0), dc(bars=8, bar=OLD))
    m.fire((0, 0))
    m.render(1000)
    m.retempo(120.0, {(0, 0): [now, None, None, None]})
    m.render(1000)
    m.stop_transport()  # the bar line it was waiting for will never come
    assert m.snapshot()["tempo"] == 120.0 and m.bar == NEW
    assert deck(m, 0)["fired_scenes"] == [0]
    assert not m.render(1000)[FADE:].any()
    m.start()
    assert np.array_equal(m.render(2 * OLD)[2 * FADE :], now.audio[2 * FADE : 2 * OLD])  # the new loop from the top, and no second switch on the old bar line
    assert m.snapshot()["song_time"] == pytest.approx(2 * OLD * 4 / NEW)


def test_load_takes_the_pending_grid_while_a_switch_waits():
    m = Mixer(tempo=128.0, quantize=4)
    m.start()
    m.render(1000)
    with pytest.raises(ValueError):
        m.load((0, 0), dc(bars=8, bar=NEW))  # not this grid, and no switch is waiting
    m.retempo(120.0, {})
    m.load((0, 0), dc(bars=8, bar=NEW))  # the grid that is coming
    m.load((1, 0), dc(bars=8, bar=OLD, level=0.5))  # the grid there is now
    m.load((2, 0), stems(np.full((200_000, 2), 0.25, dtype=np.float32), None))  # no grid: both
    with pytest.raises(ValueError):
        m.load((3, 0), dc(bars=8, bar=bar_samples(124.0)))  # neither
    m.set_quantize(0)
    for index in range(3):
        m.fire((index, 0))
    assert m.render(1000)[2 * FADE, 0] == pytest.approx(0.75)  # what fits the old grid plays at once
    assert deck(m, 0)["fired_scenes"] == [0] and deck(m, 0)["playing_scenes"] == []  # what was cut for the new one waits for it
    out = m.render(OLD - 2000 + 1000)[:, 0]
    line = OLD - 2000
    assert (out[: line + 1] == 0.75).all() and out[line + 1] != 0.75
    assert out[line + 2 * FADE] == pytest.approx(1.25)  # on the switch: the new-grid cell in, the old-grid cell out, the no-grid cell untouched
    assert deck(m, 0)["playing_scenes"] == [0] and deck(m, 1)["playing_scenes"] == [] and deck(m, 2)["playing_scenes"] == [0]


def test_unload_also_forgets_audio_given_for_the_pending_grid():
    m = Mixer(tempo=128.0, quantize=4)
    m.start()
    m.render(1000)
    m.retempo(120.0, {(0, 0): dc(bars=8, bar=NEW)})
    m.load((1, 0), dc(bars=8, bar=NEW))
    m.unload((0, 0))
    m.unload((1, 0))
    m.render(OLD)  # past the switch
    m.set_quantize(0)
    m.fire((0, 0))
    m.fire((1, 0))
    assert not m.render(1000).any()
    assert m.in_use() == {(0, 0), (1, 0)}  # fired, and waiting for a load


def test_tempo_outside_20_to_999_is_refused():
    for tempo in (19.99, 999.01, 0.0, -128.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            Mixer(tempo=tempo)
    assert (Mixer(tempo=20.0).bar, Mixer(tempo=999.0).bar) == (529_200, 10_595)
    m = Mixer(tempo=128.0, quantize=4)
    m.load((0, 0), dc(bars=8, bar=OLD))
    for tempo in (19.99, 999.01, 0.0, float("nan")):
        with pytest.raises(ValueError):
            m.retempo(tempo, {})
    assert m.snapshot()["tempo"] == 128.0 and m.bar == OLD
    m.fire((0, 0))
    assert m.render(1000)[2 * FADE, 0] == pytest.approx(1.0)  # a refused retempo unloaded nothing


def test_load_refuses_a_gridded_loop_of_the_wrong_length():
    m = Mixer(tempo=128.0, quantize=4)
    good = flat(16, OLD)
    m.load((0, 0), good)
    m.fire((0, 0))
    m.render(1000)
    short = Loop.make(np.ones((16 * OLD - 1, 2), dtype=np.float32), 16)
    with pytest.raises(ValueError):
        m.load((0, 0), [short, None, None, None])
    with pytest.raises(ValueError):
        m.load((0, 0), [good[0], None, short, None])  # one stem that does not fit refuses the cell
    with pytest.raises(ValueError):
        m.load((1, 0), dc(bars=8, bar=NEW))
    with pytest.raises(ValueError):
        m.load((1, 0), stems(np.ones((16 * OLD, 2), dtype=np.float32), 8))  # the right length for 16 bars, marked as 8
    m.fire((1, 0))
    assert (m.render(3 * OLD) == 1.0).all()  # the refused loads changed nothing: no swap on deck 0, nothing to launch on deck 1
    m.load((1, 0), stems(ramp(12_345), None))  # a loop with no grid is any length
    assert m.render(1000)[-1, 0] > 1.0


def test_retempo_refuses_loops_that_do_not_fit_the_new_grid():
    m = Mixer(tempo=128.0, quantize=4)
    m.load((0, 0), flat(16, OLD))
    m.load((1, 0), flat(16, OLD))
    m.load((2, 0), flat(16, OLD, level=0.5))  # in memory, not playing
    m.fire((0, 0))
    m.fire((1, 0))
    m.render(1000)
    with pytest.raises(ValueError):
        m.retempo(120.0, {(0, 0): flat(16, NEW), (1, 0): flat(16, OLD)})  # the second is still on the old grid
    m.fire((2, 0))
    out = m.render(3 * OLD)
    assert (out[: OLD - 1000] == 2.0).all() and (out[OLD - 1000 + FADE :] == 2.5).all()  # nothing was applied: no switch, neither cell touched, nothing unloaded
    assert m.snapshot()["tempo"] == 128.0 and m.bar == OLD
    m.retempo(120.0, {(0, 0): flat(16, NEW), (1, 0): stems(ramp(12_345), None)})  # a loop with no grid is never checked
    m.render(OLD)
    assert m.snapshot()["tempo"] == 120.0


def test_a_cell_is_four_loops_with_one_number_of_bars():
    def misshapen(bar: int) -> list[list[Loop | None]]:
        """Cells whose every loop fits a grid of `bar`, but which are not four stems of one length in bars."""
        one, two = Loop(np.ones((bar, 2), dtype=np.float32), 1), Loop(np.ones((2 * bar, 2), dtype=np.float32), 2)
        return [[one] * 5, [one, None, None], [], [one, two, None, None], [None, two, None, one]]

    m = Mixer(tempo=128.0, quantize=4)
    m.load((0, 0), flat(8, OLD))
    m.fire((0, 0))
    m.render(1000)
    for here, there in zip(misshapen(OLD), misshapen(NEW)):
        with pytest.raises(ValueError):
            m.load((0, 0), here)  # the playing cell
        with pytest.raises(ValueError):
            m.load((1, 0), here)
        with pytest.raises(ValueError):
            m.retempo(120.0, {(0, 0): flat(8, NEW), (1, 0): there})
    m.fire((1, 0))
    assert (m.render(3 * OLD) == 1.0).all()  # the mixer is as it was: no swap on deck 0, nothing to launch on deck 1, no switch
    assert m.snapshot()["tempo"] == 128.0 and m.in_use() == {(0, 0), (1, 0)} and deck(m, 1)["fired_scenes"] == [0]
    m.retempo(120.0, {(0, 0): flat(8, NEW)})
    for there in misshapen(NEW):
        with pytest.raises(ValueError):
            m.load((1, 0), there)  # nor are they taken for the grid that is coming
    whole = Loop.make(ramp(12_345), None)
    m.load((1, 0), [Loop(np.ones((OLD, 2), dtype=np.float32), 1), whole, None, None])  # a stem with no grid is not a second number of bars
    assert m.render(1000)[-1, 0] > 1.0


def test_a_refused_load_names_both_grids_while_a_switch_waits():
    m = Mixer(tempo=128.0, quantize=4)
    m.start()
    m.render(1000)
    wrong = dc(bars=8, bar=bar_samples(124.0))
    with pytest.raises(ValueError) as refused:
        m.load((3, 5), wrong)
    assert all(part in str(refused.value) for part in ("(3, 5)", "128.0", str(OLD), str(8 * OLD), str(len(wrong[0].audio))))
    assert "120.0" not in str(refused.value)
    m.retempo(120.0, {})
    with pytest.raises(ValueError) as refused:
        m.load((3, 5), wrong)
    assert all(part in str(refused.value) for part in ("(3, 5)", "128.0", str(OLD), str(8 * OLD), "120.0", str(NEW), str(8 * NEW), str(len(wrong[0].audio))))


@pytest.mark.parametrize(("beats", "k"), [(1, 5), (2, 3), (8, 2)])
def test_boundary_after_a_restart_at_an_odd_sample(beats, k):
    # the transport's zero is output sample 13123, and at 124 a beat is 21338.75 samples
    m = Mixer(tempo=124.0, quantize=beats)
    m.load((0, 0), dc(bars=1, bar=m.bar))
    m.start()
    m.render(12_345)
    m.stop_transport()
    m.render(778)
    m.start()
    boundary = round(k * m.bar * beats / 4)  # counted from the restart
    m.render(boundary - 500)
    m.fire((0, 0))
    out = m.render(1000)
    assert not out[:501].any() and out[501, 0] > 0.0  # the launch ramp starts from nothing on sample 500, the boundary
    assert m.snapshot()["song_time"] == pytest.approx((boundary + 500) * 4 / m.bar)


def test_an_empty_render_changes_nothing():
    m = Mixer(tempo=128.0, quantize=0)
    m.fire((0, 0))  # nothing is loaded for it
    m.render(1000)
    m.load((0, 0), dc(bars=8, bar=OLD))
    m.retempo(120.0, {(0, 0): dc(bars=8, bar=NEW, level=0.5)})
    m.set_deck_volume(0, 1.0)
    before = {**m.snapshot(), "in_use": m.in_use()}
    assert m.render(0).shape == (0, 2)
    assert {**m.snapshot(), "in_use": m.in_use()} == before  # still fired, not playing: the sample it will start on has not been rendered
    out = m.render(2 * BLOCK)[:, 0]
    assert out[0] == 0.0 and out[1] > 0.0 and out[-1] == pytest.approx(10 ** (6 / 20))  # the late start and the gain ramp begin with the first real sample


def performance(m: Mixer, run) -> None:
    """A short set at 999 BPM with every gain, a swap and three tempo switches in it; `run(frames)` renders."""
    old, new = m.bar, bar_samples(970.0)  # 10595 and 10911
    m.load((0, 0), stems(ramp(old), 1))
    m.load((4, 0), dc(bars=1, bar=old, level=0.5))
    m.load((1, 0), stems(ramp(5000), None))
    m.fire((0, 0))
    m.fire((4, 0))
    m.fire((1, 0))
    run(3000)
    m.set_deck_volume(0, 0.6)
    m.set_stem_mute(4, 0, True)
    m.set_crossfader(0.8)
    run(300)  # every one of those is mid-ramp
    m.set_deck_volume(0, 1.0)
    m.set_stem_mute(4, 0, False)
    m.set_deck_solo(4, True)
    run(2000)
    m.set_deck_solo(4, False)
    m.set_deck_mute(1, True)
    m.set_crossfader(0.5)
    m.load((0, 0), stems(1 - ramp(old), 1))  # swaps on bar 1
    m.set_quantize(1)
    m.load((2, 0), dc(bars=2, bar=old, level=0.25))
    m.fire((2, 0))  # off the bar, on beat 3
    run(12_000)  # across bar 1
    m.set_quantize(16)
    m.fire((5, 0))  # these two wait for bar 4, across the switch
    m.stop(1)
    m.retempo(970.0, {(0, 0): stems(ramp(new), 1), (1, 0): stems(ramp(5000), None), (2, 0): dc(bars=2, bar=new, level=0.25), (5, 0): dc(bars=1, bar=new)})
    m.fire((6, 0))  # no audio yet
    run(2000)
    m.load((6, 0), dc(bars=1, bar=new, level=0.125))  # for the grid that is coming
    m.load((0, 0), stems(ramp(old), 1))  # a swap on the bar line the switch is waiting for
    m.set_quantize(4)
    m.fire((2, 0))  # and a relaunch on it
    run(6000)  # across the switch on bar 2; (4, 0) was not given: it stops sounding and stays fired
    m.set_deck_mute(1, False)
    m.set_crossfader(0.1)
    run(40_000)  # across bar 4
    m.retempo(999.0, {(0, 0): stems(ramp(old), 1), (5, 0): dc(bars=1, bar=old)})
    m.set_quantize(0)
    m.fire((3, 0))  # no audio yet
    run(20_000)  # across the switch back
    m.retempo(970.0, {(0, 0): stems(ramp(new), 1)})
    run(700)
    m.stop_transport()  # the switch happens at once
    run(100)
    m.load((3, 0), dc(bars=1, bar=new))
    m.start()
    run(30_000)
    m.stop_all()
    run(1000)


def test_mix_is_the_same_for_any_block_size():
    def played(block: int | None) -> tuple[np.ndarray, list[dict]]:
        m = Mixer(tempo=999.0, quantize=4)
        out: list[np.ndarray] = []
        snaps: list[dict] = []

        def run(frames: int) -> None:
            step = block or frames
            out.extend(m.render(min(step, frames - done)) for done in range(0, frames, step))
            snaps.append({**m.snapshot(), "in_use": m.in_use()})

        performance(m, run)
        return np.concatenate(out), snaps

    whole, snaps = played(None)
    assert whole.shape == (117_100, 2) and np.abs(whole).max() > 1.5
    assert [snap["tempo"] for snap in snaps] == [999.0] * 5 + [970.0, 970.0, 999.0, 999.0] + [970.0] * 3  # each switch waited for its bar line, or for the stop
    for block in (512, 64, 177, 333, 5000):
        other, other_snaps = played(block)
        assert np.array_equal(other, whole)
        assert other_snaps == snaps  # meters included


@pytest.mark.parametrize("block", [1, 7])
def test_a_switch_is_the_same_a_sample_at_a_time(block):
    def played(step: int | None) -> np.ndarray:
        m = Mixer(tempo=999.0, quantize=1)
        old, new = m.bar, bar_samples(970.0)
        m.load((0, 0), stems(ramp(old), 1))
        m.load((1, 0), stems(ramp(5000), None))
        m.load((2, 0), dc(bars=1, bar=old, level=0.5))
        m.fire((0, 0))
        m.fire((1, 0))
        m.fire((2, 0))
        m.render(old // 2)
        m.fire((3, 0))  # for beat 3, with no audio
        m.load((1, 0), stems(1 - ramp(5000), None))  # a swap on the bar line
        m.set_quantize(4)
        m.stop(2)  # a stop on it
        m.retempo(970.0, {(0, 0): stems(ramp(new), 1), (1, 0): stems(ramp(5000), None), (3, 0): dc(bars=1, bar=new, level=0.25)})  # and the switch
        m.set_deck_volume(0, 0.5)
        m.render(old - old // 2 - 300)
        return np.concatenate([m.render(min(step or 1500, 1500 - done)) for done in range(0, 1500, step or 1500)])

    whole = played(None)
    assert np.abs(np.diff(whole[:, 0])).max() > 0  # something is playing
    assert np.array_equal(played(block), whole)


SCRIPT_SEED = 20261012
SCRIPT_TEMPOS = (999.0, 970.0, 940.0)  # short bars, so a script crosses a bar line every few commands
SCRIPT_OPS = ["fire"] * 6 + ["load"] * 8 + ["retempo"] * 3 + ["stop", "stop", "stop_all", "start", "stop_transport", "unload", "stem", "volume", "mute", "solo", "crossfader", "quantize"]
_script_loops: dict[tuple, list[Loop | None]] = {}


def script_loops(cell: tuple[int, int], tempo: float, take: int) -> list[Loop | None]:
    """Noise for a cell cut for `tempo`, the same every time it is asked for. Decks differ in bars and in the stems they have; scene 2 has no grid."""
    index, scene = cell
    key = (cell, None if scene == 2 else tempo, take)
    if key not in _script_loops:
        bars = None if scene == 2 else 1 + index % 2
        n = 2000 + 300 * index + 7 * take if bars is None else bars * bar_samples(tempo)
        noise = np.random.default_rng([index, scene, take, 0 if bars is None else int(tempo)])
        _script_loops[key] = [None if (index + stem) % 3 == 2 else Loop.make(noise.random((n, 2), dtype=np.float32) * 2 - 1, bars) for stem in range(4)]
    return _script_loops[key]


def scripted(seed: int, block: int, steps: int, longest: int = 3000) -> tuple[np.ndarray, list]:
    """Play `steps` random commands with a stretch of audio after each, `block` frames at a time.

    Returns the output and a trace of every snapshot, `in_use()` and refused load. Some stretches end on a bar line or a sample either side of one.
    """
    rng = random.Random(seed)
    m = Mixer(tempo=999.0, quantize=rng.choice(QUANTIZE_BEATS))
    out: list[np.ndarray] = []
    trace: list = []
    asked = 999.0  # the last tempo given to retempo: loads are cut for it, for the one playing, or now and then for neither
    for _ in range(steps):
        cell, tempo, op = (rng.randrange(DECKS), rng.randrange(3)), rng.choice(SCRIPT_TEMPOS), rng.choice(SCRIPT_OPS)
        busy = rng.choice([*sorted(m.in_use()), cell])  # mostly a cell that is playing or fired, so that commands meet on a deck
        if op == "fire":
            m.fire(rng.choice([cell, cell, busy]))
        elif op == "stop":
            m.stop(busy[0])
        elif op == "stop_all":
            m.stop_all()
        elif op == "start":
            m.start()
        elif op == "stop_transport":
            m.stop_transport()
        elif op == "load":
            try:
                m.load(busy, script_loops(busy, rng.choice([m.tempo, m.tempo, asked, asked, tempo]), rng.randrange(2)))
            except ValueError:
                trace.append("refused")
        elif op == "unload":
            m.unload(busy)
        elif op == "stem":
            m.set_stem_mute(busy[0], rng.randrange(4), rng.random() < 0.3)
        elif op == "volume":
            m.set_deck_volume(busy[0], rng.choice([0.0, 0.85, 1.0, rng.random(), 0.5 + rng.random() / 2]))
        elif op == "mute":
            m.set_deck_mute(busy[0], rng.random() < 0.3)
        elif op == "solo":
            if rng.random() < 0.4:
                m.set_deck_solo(busy[0], True)
            else:  # clear every solo, so that one of them does not silence the rest of the script
                for index in range(DECKS):
                    m.set_deck_solo(index, False)
        elif op == "crossfader":
            m.set_crossfader(rng.random())
        elif op == "quantize":
            m.set_quantize(rng.choice(QUANTIZE_BEATS))
        elif op == "retempo":
            asked = tempo
            m.retempo(tempo, {c: script_loops(c, tempo, rng.randrange(2)) for c in sorted(m.in_use() | {cell}) if rng.random() < 0.7})  # some playing cells are left out
        before = m.snapshot()
        to_bar = round((4 - before["song_time"] % 4) * m.bar / 4) if before["is_playing"] else BLOCK
        frames = min(longest, rng.choice([1, 40, FADE, to_bar, to_bar + 1, max(to_bar - 1, 1), rng.randrange(1, 3000), rng.randrange(1, 3000), rng.randrange(1, 3000)]))
        out.extend(m.render(min(block, frames - done)) for done in range(0, frames, block))
        trace.append((before, m.snapshot(), m.in_use()))
    return np.concatenate(out), trace


@pytest.mark.parametrize("script", range(12))
def test_random_scripts_are_the_same_for_any_block_size(script):
    out, trace = scripted(SCRIPT_SEED + script, 512, steps=150)
    assert np.abs(out).max() > 0.5  # something played
    for block in (64, 333, 4096):
        other, other_trace = scripted(SCRIPT_SEED + script, block, steps=150)
        assert np.array_equal(other, out)
        assert other_trace == trace  # every snapshot, meters included, and every in_use()


def test_a_random_script_is_the_same_a_sample_at_a_time():
    # many commands a few samples apart: about a bar and a half in all, with three tempo switches in it
    out, trace = scripted(SCRIPT_SEED + 1, 512, steps=150, longest=150)
    other, other_trace = scripted(SCRIPT_SEED + 1, 1, steps=150, longest=150)
    assert np.abs(out).max() > 0.5
    assert np.array_equal(other, out) and other_trace == trace
