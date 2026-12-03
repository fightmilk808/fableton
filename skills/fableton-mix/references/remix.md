# Remix

A remix is one record reflipped: its vocal is the thread, other records' drums and bass carry it, and its own beat
comes back at the end. Read `fine_tuning.md` first; this file is the shape, that one is the taste.

`pick_remix.py` chooses the lead and two or three beds (`data/mixes/<id>/remix.json`): every bed within 4% of the
lead's tempo and one step on the Camelot wheel, with real drums and bass, no grid drift, no ids in `BAD_IDS`. Its choice
is a starting point. If a check below fails for the lead, rerun with `--exclude <lead id>` and say so in the report.

## Shape (4 to 6 minutes, one tempo zone)

1. **The lead as itself, 8-16 bars**: its intro or first hook, so the ear knows whose record this is. Or its a cappella
   with bed A's drums entering through the filter (`pre()`).
2. **Verse over bed A**: the lead's vocal (`V---`) on bed A's groove (`-DBO`). Bed A's drums come in one window early.
3. **Hook on a drop**: bed A's drop, or bed B's. Something new every 16-32 bars, a bed entering a window early so the
   drums never stop.
4. **A drumless moment, 2-8 bars**: the vocal alone or over a bed's pads or break. A tempo nudge of up to 2 BPM goes
   here.
5. **Second verse over bed B (or C)**: a 16-bar join between beds, incoming `pre()`, outgoing `tail()` one window under.
6. **A drop with no vocal**: a bed as itself, or one line of the lead cut on the grid and stuttered (the word on the
   beats, then eighths, sixteenths, a bar of nothing), answered by the bed.
7. **Last hook on the lead's own beat** (its record as itself) or on the hardest bed, then the outro: a callback line
   from the first verse, the fade.

## Rules

- **Every lead vocal rides a bass bed.** The lead plays as itself only at the open and the close.
- **Tempo.** Set the session so the lead and every bed are within 4% (a sustained singer within about 1%). A bed marked
  `tempo_ratio` 2.0 or 0.5 is half-time: cut the lead's bars as raw clips at the session tempo, since a library load
  needs 0.78-1.45 x the track's BPM.
- **Pitch.** `tuned_chroma.py <id> bass <phrases>` on each bed's phrases and `tuned_chroma.py <id> vocals <phrases>` on
  the lead's; pair shared or related roots. Pitch is necessary, not sufficient.
- **Timing.** `phrase_offsets.py <lead> <beds>`: over the phrases that overlap, drum offsets agree within about 20 ms.
  A lead whose library phrases start before its real downbeats is cut as raw clips from the real downbeats.
- **Words.** Transcribe the lead's vocal stem (any speech-to-text with word times) to find verses, hooks and who is on
  each verse. Use explicit versions, not radio edits.
- **Levels** (`fine_tuning.md`): beds -15 dBFS RMS, a rap vocal -26 over a bed ducked 1.1 dB, a sung line -23, quiet
  sections 1.5 to 6 dB under the beds. `levels.py` measures every stem combination per window for `fader()`.
- **Before the bounce**: `fableton set check`, then `estimate.py` for holes and steps. After it: `cells.py`. A cell
  under -40 with no vocal on it reads as broken, not as a pause.

## Tools

This skill's `scripts/`: `pick_remix.py`, `levels.py`, `phrase_offsets.py`, `tuned_chroma.py`, `stemcells.py`,
`loud8.py`, `estimate.py`, `cells.py`, `master.py`, `record_mix.py`, `vj_loops.py`. The bounce is
`fableton set bounce` (see the trap about stems that share a sound in `fine_tuning.md`).
