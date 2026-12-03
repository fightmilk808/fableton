# Cue sheet

A cue sheet is a Python plan read by `fableton set`: `TEMPO0`, `BPM`, `APPEARANCES` (a track on
a deck from a window, with its phrases, stems and level) and `EVENTS` (tempo, stem and volume
changes at a beat inside a window). Start from `sets/example.py` and "Scripted sets" in the repo
README.

## Helpers worth writing at the top of a sheet

The plan format is plain dicts, so the join recipe is a few small functions you define yourself:

- `pre(deck, window)`: an incoming bed one window early, -6 dB rising to -3 dB under the outgoing
  one, filter opening.
- `tail(deck, window)`: the outgoing bed one window under the next, -6 to -12 dB, bass off,
  filter closing.
- `ramp(window, start_bpm, end_bpm)`: four tempo events across a window.
- `thin_out(...)`: bass then drums off for the last two bars before a cut (`thin=True` on an
  appearance does this).
- `fader(track, phrases, target_db)`: the fader value that puts a bed at a target RMS, from
  `levels.py`'s output.

## Shape of a 20-minute mix

- Tempo arc: 92 → 110 → 140 → 156 → 140. Changes happen inside drumless moments.
- About one track in three carries an acapella, never more than three sources at once.
- Vocals are teased over the previous track before their own track lands.
- A soft version comes before the heavy one. Bass and drums go out for the last two bars
  before a cut.
- A callback to an early vocal at the close. Put the strongest ending last.
- Joins overlap. The outgoing deck carries one window under the next track (`tail()`), instead
  of a hard drop-out.

## Rules that caused real problems

- Sections are 8 or 16 bars. A 32-bar section is two consecutive 16-bar entries, because
  Live imports files longer than about a minute as unwarped samples.
- A reused deck's stems and fader are set at beat 29.5 of the previous window.
- Check every phrase in `track-maps.json` for silence before using it (one phrase was empty
  for its first three bars).
- Levels: keep the master under -1 dB true peak. Early takes clipped hundreds to thousands of
  samples.

## Procedure

1. Read the tracklist and the track maps for each track.
2. Lay out the arc in blocks (92, 110, 140, 156, 140) and place the tracks inside them.
3. Write the appearances. Give each one a phrase list and a fader level from the level table in
   `fine_tuning.md`.
4. Run `fableton set check`. Fix every reported load, move or launch error before playing.
5. Listen. A cue sheet that passes the check can still sound wrong: the check does not hear
   audio.
