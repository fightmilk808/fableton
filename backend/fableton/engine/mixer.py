"""Everything you can hear, as a pure class: commands in, `render(frames)` out.

No audio device, no files and no threads, so every launch, stop, wrap, gain move and tempo switch can be tested to the sample.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

from fableton.engine.state import DECKS, QUANTIZE_BEATS, STEMS, DeckState

SR = 44100
BLOCK = 512  # also the length of every gain ramp, whatever size of block `render` is asked for
FADE = 176  # 4 ms: the ramp at each end of a loop and at every launch, stop and swap

Cell = tuple[int, int]  # (deck, scene)


def bar_samples(tempo: float) -> int:
    """Samples in one bar at `tempo`: a whole number, so loops cut to it cannot drift apart."""
    return round(240 * SR / tempo)


def fader_gain(value: float) -> float:
    """The gain of a deck fader at `value`, 0 to 1: 0.85 is unity, 1.0 is +6 dB, 0.4 is -18 dB, and below 0.4 it falls in a straight line to silence at 0."""
    if value >= 0.4:
        return 10 ** (40 * (value - 0.85) / 20)
    return fader_gain(0.4) * value / 0.4


def crossfade_gains(x: float) -> tuple[float, float]:
    """The gains of side A and side B with the crossfader at `x`, 0 to 1: both full in the centre, A silent at 1 and B silent at 0."""
    return min(1.0, 2 * (1 - x)), min(1.0, 2 * x)


@dataclass(frozen=True, eq=False)  # eq=False: two loops are the same only if they are the same object
class Loop:
    """One stem of a cell, in memory.

    Attributes:
        audio: float32 samples, shape `(n, 2)`. The mixer wraps the loop at `n`.
        bars: Length in session bars, when `n` is that many bars; None for a loop with no grid,
            which wraps at whatever length it has.
    """

    audio: np.ndarray
    bars: int | None

    @classmethod
    def make(cls, audio: np.ndarray, bars: int | None) -> Loop:
        """Copy `audio`, fade `FADE` samples in and out so the wrap is silent, and lock the copy.

        Raises:
            ValueError: if `audio` is not `(n, 2)` with at least one sample.
        """
        audio = np.array(audio, dtype=np.float32)
        if audio.ndim != 2 or audio.shape[1] != 2 or len(audio) == 0:
            raise ValueError(f"a loop is stereo samples of shape (n, 2), got {audio.shape}")
        k = min(FADE, len(audio) // 2)
        fade = (np.arange(k, dtype=np.float32) / max(k, 1))[:, None]
        audio[:k] *= fade
        audio[len(audio) - k :] *= fade[::-1]
        audio.flags.writeable = False  # `render` hands out views of it
        return cls(audio, bars)


@dataclass
class _Voice:
    """One launch of a cell: its loops and where they sit in the output. Samples are counted as `Mixer._pos` counts them."""

    scene: int
    loops: list[Loop | None]
    top: int  # output sample on which the loops were, or would have been, at their first sample
    fade_in: int  # output sample the ramp up starts on; later than `top` for a late start, a swap or a tempo switch
    fade_out: int | None = None  # output sample the ramp down starts on, once the voice is on its way out
    swap: list[Loop | None] | None = None  # audio `load` gave the cell while it was sounding: it takes over, in place, on `swap_at`
    swap_at: int = 0  # output sample of that swap, a bar line


@dataclass
class _Gain:
    """A level that moves in a straight line over `BLOCK` samples each time it is changed: `a` on output sample `start`, `b` from `BLOCK` samples later."""

    a: float = 1.0
    b: float = 1.0
    start: int = 0

    def move(self, to: float, at: int) -> None:
        """Start moving to `to` on output sample `at`, from wherever the level has got to. Nothing starts if it is already going there."""
        if to != self.b:
            self.a, self.b, self.start = self.level(at), to, at

    def level(self, at: int) -> float:
        """The level on output sample `at`, which is not before `start`."""
        if at >= self.start + BLOCK:
            return self.b
        return self.a + (self.b - self.a) * (at - self.start) / BLOCK

    def over(self, t0: int, t1: int) -> float | np.ndarray:
        """The level on output samples `t0` up to `t1`, none of them before `start`: one number if it does not move in them, else a column to multiply audio by.

        A sample's level depends only on which output sample it is, never on where the stretch begins or ends.
        """
        end = self.start + BLOCK
        if self.a == self.b or t0 >= end:
            return self.b
        steps = np.arange(t0 - self.start, min(t1, end) - self.start, dtype=np.float32) / BLOCK
        level = np.full((t1 - t0, 1), self.b, dtype=np.float32)
        level[: len(steps), 0] = self.a + (self.b - self.a) * steps
        return level


@dataclass
class _Deck:
    """All the mixer keeps for one deck. It has at most one launch or stop pending: `fire` clears `stop_at`, `stop` clears `fired`."""

    voice: _Voice | None = None  # the scene that is playing; always None while the transport is stopped
    tails: list[_Voice] = field(default_factory=list)  # earlier voices still fading out
    fired: int | None = None  # the scene waiting to launch; armed, while the transport is stopped
    fire_at: int = 0  # output sample of that launch: already past if the scene is waiting for its audio; `start` sets it for an armed one
    stop_at: int | None = None  # output sample of a pending stop
    volume: float = 0.85  # the fader, 0 to 1
    muted: bool = False
    soloed: bool = False
    stems_muted: list[bool] = field(default_factory=lambda: [False] * len(STEMS))
    gain: _Gain = field(default_factory=_Gain)  # fader, mute and solo, as one level
    stems: list[_Gain] = field(default_factory=lambda: [_Gain() for _ in STEMS])  # each stem's mute, as a level
    meter: float = 0.0  # peak after `gain` since the last `snapshot`


@dataclass
class _Switch:
    """A tempo change waiting for its bar line."""

    at: int  # output sample of that bar line, on the grid it leaves
    tempo: float
    bar: int  # samples per bar at `tempo`
    loops: dict[Cell, list[Loop | None]]  # all that will be in memory afterwards


class Mixer:
    """Eight decks of looping cells on one sample clock, mixed through stem mutes, deck faders, mutes, solos and a crossfader.

    Commands are called between `render` calls and take effect on exact samples, so the output is
    the same whatever block sizes `render` is called with.

    Attributes:
        tempo: Session tempo in BPM, as it was asked for. After `retempo` it is the old one until the switch.
        bar: Samples per bar at that tempo.
        quantize: The launch grid in beats; 0 is off.

    Raises:
        ValueError: if `tempo` is not from 20 to 999 BPM or `quantize` is not one of `QUANTIZE_BEATS`.
    """

    def __init__(self, tempo: float = 128.0, quantize: int = 4):
        self.bar = _session_bar(tempo)
        self.tempo = tempo
        self.set_quantize(quantize)
        self._playing = False
        self._pos = 0  # output samples rendered since the mixer was made; it never goes back, so a fade can outlive a stop
        self._zero = 0  # the output sample the clock reads `_beats_offset` on: the transport start, then the last tempo switch. It follows `_pos` while stopped
        self._beats_offset = 0.0  # song position of that sample, in beats: a whole number of bars
        self._decks = [_Deck() for _ in range(DECKS)]
        self._loops: dict[Cell, list[Loop | None]] = {}
        self._switch: _Switch | None = None  # only ever set while the transport is running
        self._crossfader = 0.5
        self._sides = [_Gain(), _Gain()]  # side A is decks 0 to 3, side B is decks 4 to 7

    def load(self, cell: Cell, loops: list[Loop | None]) -> None:
        """Put a cell's four stems in memory; None is a stem the cell does not have.

        A cell fired earlier whose boundary has gone by starts on the next sample, at the position
        it would have reached. A cell that is sounding, heard or muted, changes to the new audio in
        place on the next bar line: the position carries on, and old and new crossfade over `FADE` samples.

        While `retempo` is waiting for its bar line, loops cut for the tempo that is coming are taken
        too: they are kept for the switch, and nothing plays them before it.

        Raises:
            ValueError: if `loops` is not four entries, if those with a grid are not all the same
                number of bars, or if one of them is not exactly its `bars` at the session tempo or
                the one that is coming. Nothing is loaded.
        """
        loops = _cell_loops(cell, loops)
        bad = _misfit(loops, self.bar)
        coming = self._switch is not None and _misfit(loops, self._switch.bar) is None
        if bad is not None and not coming:
            raise _wrong_length(cell, bad, self.tempo, self.bar, self._switch)
        if coming:
            self._switch.loops[cell] = loops
        if bad is None:
            self._loops[cell] = loops
            voice = self._decks[cell[0]].voice
            if voice is not None and voice.scene == cell[1]:
                voice.swap, voice.swap_at = loops, self._next_boundary(4)

    def unload(self, cell: Cell) -> None:
        """Forget a cell's audio. If it is playing it fades out now; if it is fired or armed, that is dropped."""
        deck, scene = cell
        state = self._decks[deck]
        self._loops.pop(cell, None)
        if self._switch is not None:
            self._switch.loops.pop(cell, None)
        if state.fired == scene:
            state.fired = None
        if state.voice is not None and state.voice.scene == scene:
            self._fade_out(state, self._pos)
            state.stop_at = None

    def fire(self, cell: Cell) -> None:
        """Launch a cell on the next quantize boundary, in place of whatever its deck is playing.

        Starts the transport if it is stopped. A cell that is already playing starts again from the
        top. A cell with no audio in memory launches as soon as `load` gives it some.
        """
        deck, scene = cell
        self.start()
        state = self._decks[deck]
        state.fired, state.fire_at, state.stop_at = scene, self._next_boundary(self.quantize), None

    def stop(self, deck: int) -> None:
        """Stop a deck on the next quantize boundary. A launch that has not happened yet is dropped at once."""
        state = self._decks[deck]
        state.fired = None
        if state.voice is not None:
            state.stop_at = self._next_boundary(self.quantize)

    def stop_all(self) -> None:
        """Stop every deck on the next quantize boundary."""
        for index in range(DECKS):
            self.stop(index)

    def start(self) -> None:
        """Start the transport. Armed cells launch from the top on the first sample; nothing changes if it is running."""
        if self._playing:
            return
        self._playing = True
        for deck in self._decks:
            deck.fire_at = self._zero

    def stop_transport(self) -> None:
        """Fade the output out and reset the clock, leaving each deck's scene armed for the next start.

        The clock is stopped and on zero at once. What was sounding ramps down over `FADE` samples,
        which `render` plays out while the transport is stopped, and which carry on untouched if it
        starts again before they are done.

        A deck that was about to change keeps that: a fired scene is the one left armed, and a deck
        with a stop pending is left empty. A tempo switch that was waiting for its bar line happens now.
        """
        for deck in self._decks:
            if deck.voice is not None and deck.fired is None and deck.stop_at is None:
                deck.fired = deck.voice.scene
            self._fade_out(deck, self._pos)
            deck.stop_at = None
        self._playing, self._zero, self._beats_offset = False, self._pos, 0.0
        if self._switch is not None:
            self._adopt(self._switch)

    def set_quantize(self, beats: int) -> None:
        """Set the grid that fires and stops from now on wait for.

        Raises:
            ValueError: if `beats` is not one of `QUANTIZE_BEATS`.
        """
        if beats not in QUANTIZE_BEATS:
            raise ValueError(f"quantize is one of {QUANTIZE_BEATS} beats, got {beats!r}")
        self.quantize = beats

    def set_stem_mute(self, deck: int, stem: int, on: bool) -> None:
        """Mute or unmute one stem of a deck, whichever cell the deck plays. The level moves over the next `BLOCK` samples."""
        state = self._decks[deck]
        state.stems_muted[stem] = bool(on)
        state.stems[stem].move(0.0 if on else 1.0, self._pos)

    def set_deck_volume(self, deck: int, value: float) -> None:
        """Set a deck's fader, 0 to 1 with 0.85 as unity (`fader_gain`); values outside that are held to it. The level moves over the next `BLOCK` samples."""
        self._decks[deck].volume = min(1.0, max(0.0, float(value)))
        self._move_deck_gains()

    def set_deck_mute(self, deck: int, on: bool) -> None:
        """Mute or unmute a deck. The level moves over the next `BLOCK` samples."""
        self._decks[deck].muted = bool(on)
        self._move_deck_gains()

    def set_deck_solo(self, deck: int, on: bool) -> None:
        """Solo or unsolo a deck: while any deck is soloed, the soloed ones are heard, muted or not, and the rest are silent. The levels move over the next `BLOCK` samples."""
        self._decks[deck].soloed = bool(on)
        self._move_deck_gains()

    def set_crossfader(self, value: float) -> None:
        """Set the crossfader, 0 (side A, decks 0 to 3) to 1 (side B, decks 4 to 7); values outside that are held to it. The levels move over the next `BLOCK` samples."""
        self._crossfader = min(1.0, max(0.0, float(value)))
        for side, gain in zip(self._sides, crossfade_gains(self._crossfader)):
            side.move(gain, self._pos)

    def retempo(self, tempo: float, loops: dict[Cell, list[Loop | None]]) -> None:
        """Change the session tempo, with the cells' audio cut for the new one, on the next bar line; at once if the transport is stopped.

        On that bar line the clock carries on, each playing cell in `loops` crossfades to its new
        loops at the matching position (`round(old_pos * new_len / old_len)`), and a launch or stop
        that is waiting lands on the beat it was waiting for. A playing cell with no grid carries on
        untouched if it is in `loops`.

        `loops` becomes all that is in memory, but no cell is forgotten for not being in it. A fired
        or armed one stays so and waits for `load`. A playing one fades out on the bar line and stays
        fired: when `load` gives it audio for the new tempo it comes back at the position it would
        have reached. Only a deck that was about to change differs: with a stop pending the cell is
        dropped, and with another launch pending that launch is all the deck waits for.

        Until then nothing changes, and `tempo` and `bar` are the old ones. A second call before the
        switch replaces the first.

        Raises:
            ValueError: if `tempo` is not from 20 to 999 BPM, or a cell's loops are not four entries,
                or those with a grid are not all the same number of bars, or one of them is not
                exactly its `bars` at `tempo`. Nothing is changed.
        """
        bar = _session_bar(tempo)
        loops = {cell: _cell_loops(cell, stems) for cell, stems in loops.items()}
        for cell, stems in loops.items():
            if (bad := _misfit(stems, bar)) is not None:
                raise _wrong_length(cell, bad, tempo, bar)
        switch = _Switch(self._next_boundary(4), tempo, bar, loops)
        if self._playing:
            self._switch = switch
        else:
            self._adopt(switch)

    def render(self, frames: int) -> np.ndarray:
        """Mix the next `frames` samples, and move the clock on if the transport is running.

        Returns:
            float32 audio of shape `(frames, 2)`. While the transport is stopped that is the end of
            the fade `stop_transport` began, then silence.
        """
        out = np.zeros((frames, 2), dtype=np.float32)
        ahead = frames if self._switch is None else min(frames, self._switch.at - self._pos)  # samples before the bar line a tempo switch is waiting for
        if ahead:
            self._mix(out[:ahead])
        if ahead < frames:  # the switch is on a sample of this block: from it on, mix on the new grid
            self._apply_switch()
            self._mix(out[ahead:])
        return out

    def snapshot(self) -> dict:
        """The mixer's state as plain values, under the field names of `EngineState` and `DeckState`.

        A deck's `meter` is its peak after its fader, mute and solo and before the crossfader, over
        everything rendered since the last call: reading it sets it back to zero.
        """
        decks = [
            asdict(DeckState(volume=d.volume, muted=d.muted, soloed=d.soloed, stems_muted=d.stems_muted, meter=d.meter, playing_scenes=[] if d.voice is None else [d.voice.scene], fired_scenes=[] if d.fired is None else [d.fired]))
            for d in self._decks
        ]
        for deck in self._decks:
            deck.meter = 0.0
        return {"tempo": self.tempo, "is_playing": self._playing, "song_time": self._song_time(), "quantize": self.quantize, "crossfader": self._crossfader, "decks": decks}

    def in_use(self) -> set[Cell]:
        """The cells that are playing, fired or armed: the ones whose audio has to stay in memory."""
        cells: set[Cell] = set()
        for index, deck in enumerate(self._decks):
            if deck.voice is not None:
                cells.add((index, deck.voice.scene))
            if deck.fired is not None:
                cells.add((index, deck.fired))
        return cells

    def _song_time(self) -> float:
        """The clock: the position of the next sample to render, in beats since the transport started."""
        return self._beats_offset + (self._pos - self._zero) * 4 / self.bar

    def _next_boundary(self, beats: int) -> int:
        """The output sample of the first boundary not rendered yet on a grid of `beats` beats; this very sample if `beats` is 0.

        Boundaries are whole steps of `beats` in song time, each rounded to a sample on its own.
        """
        if beats == 0:
            return self._pos
        k = math.floor(self._song_time() / beats)
        while (at := self._zero + round((k * beats - self._beats_offset) * self.bar / 4)) < self._pos:
            k += 1
        return at

    def _move_deck_gains(self) -> None:
        """Start every deck's level moving to what its fader, its mute and the solos now ask for."""
        solo = any(deck.soloed for deck in self._decks)
        for deck in self._decks:
            heard = deck.soloed if solo else not deck.muted  # solo beats mute
            deck.gain.move(fader_gain(deck.volume) if heard else 0.0, self._pos)

    def _adopt(self, switch: _Switch) -> None:
        """Take a tempo switch's tempo, grid and loops, and have no switch waiting."""
        self.tempo, self.bar, self._loops, self._switch = switch.tempo, switch.bar, switch.loops, None

    def _apply_switch(self) -> None:
        """Change the grid on the next sample to render, the bar line `retempo` was waiting for.

        The clock's zero moves here, so song time carries on. What was placed on the old grid moves
        to the new one: each pending launch and stop, and each playing voice, which is replaced by
        one of its new loops at the matching position, or left fired at that position if it was
        given none.
        """
        switch = self._switch
        at, old, new = switch.at, self.bar, switch.bar

        def moved(sample: int) -> int:
            """Where a launch or stop placed on the old grid falls on the new one."""
            if sample > at:  # still to come: the same beat, counted from here on the new grid
                return at + round(round((sample - at) * 4 / old) * new / 4)
            return at - round((at - sample) * new / old)  # gone by, for a cell that waits for its audio: as far back in bars

        for index, deck in enumerate(self._decks):
            if deck.fired is not None:
                deck.fire_at = moved(deck.fire_at)
            if deck.stop_at is not None:
                deck.stop_at = moved(deck.stop_at)
            voice = deck.voice
            if voice is None:
                continue
            loops = switch.loops.get((index, voice.scene))
            length = _grid_length(voice.loops)  # the length of every gridded stem: `_cell_loops` and `_misfit` let a cell have only one, so its first stem speaks for it
            if loops is None:  # not given: it has nothing to play on the new grid, but unless its deck was about to change it stays fired, placed where the loops it is given later would have been
                if deck.fired is None and deck.stop_at is None:
                    deck.fired, deck.fire_at = voice.scene, voice.top if length is None else at - round((at - voice.top) % length * new / old)
                self._fade_out(deck, at)
                deck.stop_at = None
            elif length is not None:  # a voice with no grid carries on untouched
                fresh = _grid_length(loops)
                top = voice.top if fresh is None else at - round((at - voice.top) % length * fresh / length)
                self._fade_out(deck, at)
                deck.voice = _Voice(voice.scene, loops, top=top, fade_in=at)
        self._beats_offset += (at - self._zero) * 4 / old  # a whole number of bars, so this is exact
        self._zero = at
        self._adopt(switch)

    def _mix(self, out: np.ndarray) -> None:
        """Mix the next `len(out)` samples into `out`, which is silence, and move on. No tempo switch falls inside them."""
        t0, t1 = self._pos, self._pos + len(out)
        for index, deck in enumerate(self._decks):
            if self._playing:
                self._apply_due(index, deck, t0, t1)
            audio = self._deck_audio(deck, t0, t1)
            if audio is not None:
                audio = _scaled(audio, deck.gain.over(t0, t1))
                deck.meter = max(deck.meter, float(np.abs(audio).max()))
                out += _scaled(audio, self._sides[index * 2 // DECKS].over(t0, t1))
            deck.tails = [voice for voice in deck.tails if voice.fade_out + FADE > t1]
        self._pos = t1
        if not self._playing:
            self._zero = t1  # a stopped clock stays on zero

    def _apply_due(self, index: int, deck: _Deck, t0: int, t1: int) -> None:
        """Carry out what the deck has pending before output sample `t1`, in the order it falls: a swap, and a launch or a stop."""
        loops = self._loops.get((index, deck.fired)) if deck.fired is not None and deck.fire_at < t1 else None
        at = None  # the output sample the deck's voice ends on, if a launch or a stop is due
        if loops is not None:  # otherwise the launch waits for `load`, and what is playing carries on
            at = max(deck.fire_at, t0)  # `t0` when the audio came late: it joins in phase
        elif deck.stop_at is not None and deck.stop_at < t1:
            at = deck.stop_at
        voice = deck.voice
        if voice is not None and voice.swap is not None and voice.swap_at < (t1 if at is None else at):  # a swap on the sample the voice ends on is not worth making
            self._fade_out(deck, voice.swap_at)
            deck.voice = _Voice(voice.scene, voice.swap, top=voice.top, fade_in=voice.swap_at)
        if at is None:
            return
        self._fade_out(deck, at)
        if loops is not None:
            deck.voice = _Voice(deck.fired, loops, top=deck.fire_at, fade_in=at)
            deck.fired = None
        else:
            deck.stop_at = None

    @staticmethod
    def _fade_out(deck: _Deck, at: int) -> None:
        """Start ramping the deck's playing voice down on output sample `at`."""
        if deck.voice is not None:
            if deck.voice.fade_in < at:  # a voice replaced on the very sample it was to come in on never sounds
                deck.voice.fade_out = at
                deck.tails.append(deck.voice)
            deck.voice = None

    @staticmethod
    def _deck_audio(deck: _Deck, t0: int, t1: int) -> np.ndarray | None:
        """What the deck's stems add up to over output samples `t0` up to `t1`, each after its mute, or None if that is silence."""
        audio = None
        for voice in (*deck.tails, deck.voice):
            if voice is None:
                continue
            a = max(t0, voice.fade_in)
            b = t1 if voice.fade_out is None else min(t1, voice.fade_out + FADE)
            if a >= b:
                continue
            part = np.zeros((b - a, 2), dtype=np.float32)
            for loop, gain in zip(voice.loops, deck.stems):
                if loop is not None:
                    part += _scaled(_read(loop, a - voice.top, b - a), gain.over(a, b))
            _ramp(part, a, voice.fade_in, rising=True)
            if voice.fade_out is not None:
                _ramp(part, a, voice.fade_out, rising=False)
            if audio is None:
                audio = np.zeros((t1 - t0, 2), dtype=np.float32)
            audio[a - t0 : b - t0] += part
        return audio


def _session_bar(tempo: float) -> int:
    """`bar_samples(tempo)`, for a tempo the mixer can run at.

    Raises:
        ValueError: if `tempo` is not from 20 to 999 BPM.
    """
    if not 20 <= tempo <= 999:  # NaN fails this too
        raise ValueError(f"tempo is from 20 to 999 BPM, got {tempo!r}")
    return bar_samples(tempo)


def _cell_loops(cell: Cell, loops: list[Loop | None]) -> list[Loop | None]:
    """The mixer's own list of a cell's loops, one entry for each stem.

    Raises:
        ValueError: if there are not four entries, or the loops with a grid are not all the same number of bars.
    """
    loops = list(loops)
    if len(loops) != len(STEMS):
        raise ValueError(f"cell {cell}: a cell is {len(STEMS)} loops, one for each stem with None for a stem it does not have, got {len(loops)}")
    bars = {loop.bars for loop in loops if loop is not None and loop.bars is not None}
    if len(bars) > 1:
        raise ValueError(f"cell {cell}: the loops of a cell are all the same number of bars, got {sorted(bars)}")
    return loops


def _misfit(loops: list[Loop | None], bar: int) -> Loop | None:
    """The first loop that has a grid and is not exactly its `bars` on a grid of `bar` samples a bar, or None if they all fit. A loop with no grid fits any."""
    return next((loop for loop in loops if loop is not None and loop.bars is not None and len(loop.audio) != loop.bars * bar), None)


def _wrong_length(cell: Cell, loop: Loop, tempo: float, bar: int, coming: _Switch | None = None) -> ValueError:
    """The error for a loop of `cell` that fits neither the grid of `tempo` nor that of the tempo switch that is waiting, if one is."""
    fits = f"{loop.bars * bar} samples at {tempo} BPM ({bar} a bar)"
    if coming is not None:
        fits += f", or {loop.bars * coming.bar} at {coming.tempo} BPM ({coming.bar} a bar) from the tempo switch that is waiting"
    return ValueError(f"cell {cell}: a loop of {loop.bars} bars is {fits}; got {len(loop.audio)}")


def _grid_length(loops: list[Loop | None]) -> int | None:
    """The length in samples of the cell's loops that have a grid, read from the first of them, or None if none has."""
    return next((len(loop.audio) for loop in loops if loop is not None and loop.bars is not None), None)


def _read(loop: Loop, pos: int, frames: int) -> np.ndarray:
    """`frames` samples of the loop from `pos` samples past its top, wrapping at its end. May be a view."""
    pos %= len(loop.audio)
    if pos + frames <= len(loop.audio):
        return loop.audio[pos : pos + frames]
    return loop.audio.take(np.arange(pos, pos + frames), axis=0, mode="wrap")


def _scaled(audio: np.ndarray, level: float | np.ndarray) -> np.ndarray:
    """`audio` at `level`, as `_Gain.over` gives it. At a level of 1 that is `audio` itself, which may be a loop's own samples: never write to the result."""
    return audio if isinstance(level, float) and level == 1.0 else audio * level


def _ramp(part: np.ndarray, at: int, start: int, rising: bool) -> None:
    """Scale `part`, whose first sample is output sample `at`, by the `FADE`-sample linear ramp that starts on `start`."""
    lo, hi = max(at, start), min(at + len(part), start + FADE)
    if lo < hi:
        gain = np.arange(lo - start, hi - start, dtype=np.float32) / FADE
        part[lo - at : hi - at] *= (gain if rising else 1 - gain)[:, None]
