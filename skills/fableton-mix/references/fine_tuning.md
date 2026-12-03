# Fine tuning: what listening taught, and what the tools can't hear

Distilled from many takes of reflips, rock-over-bass mashups and long mixes, each one listened to and the
reaction written down, or measured to explain what was heard. Read this before writing a cue sheet;
`cue_sheet.md` is the skeleton, this is the taste.

## What worked

- **Something new every 16-32 bars.** The best stretch of any take: a bed lands as itself with its own vocal, a
  foreign rap acapella rides the next bed's instrumental, then a drop, with each bed entering a window early so the
  drums never stop. Model everything on that.
- **A rock chorus on a bass drop**, when the pitch classes match (an E minor chorus over a bass line on G). The vocal
  stem warped bar by bar.
- **A record as itself for one window first**, then its riff and verse over another record's bass bed. The ear
  learns whose record it is before you flip it.
- **A call and an answer across records**: a line from one record, a hook from another that completes the thought.
- **A spoken sample cut on the grid and stuttered** (the word on the beats, then eighths, sixteenths, a bar of
  nothing), answered by a record whose hook finishes the idea.
- **The second record present before its words**: put its own pads and bass under the first record's a cappella,
  then open the build through the filter.
- Don't touch a section the listener liked; re-cut around it.

## What failed

- **A playlist with interruptions.** Rock records played as themselves with a bass drop between them is not a flip.
  Every rock vocal and riff rides a bass bed.
- **Hard 8-bar swaps** where the outgoing bed stops dead and the tempo jumps 5-7%. The fix is the 16-bar join:
  incoming bed early with its filter opening, outgoing bed one window under it with bass off and filter closing,
  tempo ramps of four steps.
- **Pitch is necessary, not sufficient.** A verse can sit on a bed with the same root and still sound wrong. When a
  pairing fails and another bed works, move the whole section to the bed that worked.
- **Clutter.** Two melodies at once (a synth hook under a sung line) plus an added snare. Cleanup means fewer layers:
  drums alone, then drums and bass, the melody only for the climb. Check the grid first so you can say whether
  timing is the problem.
- **Library phrases that start off the downbeat.** Some tracks' detected phrases start beats before the real drop,
  so any vocal laid on them is that many beats off. Cut those tracks as raw clips from the real downbeats.
- **"Some of a hook" means a line, late.** Turning a whole chant phrase on from bar one was too much; the keeper was
  the last two bars before the verse. Give a taste and let the listener ask for more.
- **Out means out.** A record the listener rules out leaves every appearance.
- **When two records are named with a slash, build them playing together**, not one after the other.

## Bad copies and edits

- A download can be the wrong file: a music-video rip with gaps cut in, a radio edit with blanked words. Before
  trusting a download, compare its length with the release and look for `silencedetect` gaps. spotDL falls back to a
  video when YouTube Music has no match; `--audio soundcloud` or Bandcamp often has the album version.
- To find radio edits, transcribe the vocal stem and count the words an edit blanks; a full rap record with none is a
  clean edit. Replace it with a new library row, check its grid against the old one, then swap the id in cue sheets.
- To line an explicit file up with a clean one, cross-correlate the drum stems' onsets at three points. Whole-file
  waveform correlation locks onto the loop and lies.

## Levels

| Thing | Target (dBFS RMS) | Note |
|---|---|---|
| Bass bed (drums + bass + other over the phrase) | -12.5 reflip, -13.5 rock-over-bass | `fader()` from the levels json |
| Rap acapella | -24.5 | |
| Sung or spoken line | -23 | |
| Rock vocal clip, levelled in the file | -19 over its loudest 8 s | -23 buried them under the beds |
| Rock guitar clip | -15 | riffs lead, not fill |
| A bass stem as the bass | -14 | the bed's own bass off under it |
| Bed entering early | -6 -> -3 dB under the outgoing bed | `pre()` |
| Outgoing tail | -6 -> -12 dB, bass off, filter closing | `tail()` |

- **"Thin" can be a level step, not a missing stem.** After a loud drop, a bed ducked 2.8 dB under a vocal lost 4 dB
  in the 30-120 Hz band. Measure the low band per window across the join before swapping basses. Don't duck a bed
  more than about 1 dB under a rap vocal right after a drop; hold the low end and let the vocal sit 10-12 dB under.
- A bed under a verse the listener likes can sit 2 dB hotter than the default.
- A bed's quiet lead-in phrase needs its own level (one measured 9 dB under its drop).
- After trimming a whole imported block by a flat amount, list every window more than 2 dB under its neighbours and
  fix or flag each.
- `fader()` adds stem powers. Where two stems share a sound (a wobble in both drums and bass) the bed lands about
  2 dB over the target; measure the stems summed as audio instead.
- Before using a phrase, print each stem per two beats across it. A phrase can average full and still be half bass,
  half near-silence. After a bounce, print the full mix per two beats (`cells.py`) and fix any cell under -40: a
  muted bar with no vocal on it reads as broken, not as a pause.

## Pairings by pitch class

Run `tuned_chroma.py <id> bass <phrases>` on the bed's drops and `... vocals ...` on the vocal, and pair shared or
related roots (relative major and minor count). Pitch rules a pairing out; it never rules one in.

## Timing

- Line a vocal up by drum attacks, not onset strength. Band-pass each drum stem above 2 kHz as the bounce plays it and
  compare the lag against the clock. Onset strength put a vocal 20-40 ms early.
- Check an acapella on a new bed by comparing its onset phase on the 8th/16th grid with the same measure on its own
  record; they should match within a few milliseconds.
- A sparse beat can defeat the beat tracker (a 34 ms fit at any seed). Use such a record's vocal only.

## Tempo

- One zone at a time, climbing. Changes over 2 BPM are ramps of four steps across the window before, or they happen
  in a drumless moment (a thinned-out bed, an a cappella, a spoken line).
- No vocal more than 4% off its own tempo; 3.8% on a sustained singer sounded wrong, 1% did not.
- Half-time records double. Cut them as raw clips at half the session tempo, or check that the loader's
  0.78-1.45 x BPM window allows a library load.
- A tempo glide on an outgoing segment under 16 bars can render with a long silence after it. Give a gliding segment
  16+ bars, or stretch the next bed to the outgoing tempo.

## The set engine's traps

- `P()` phrase numbers are library indexes, not track-map positions.
- Cached phrase slices go stale when a grid moves; delete `phrase-*.wav` before precut after any grid change.
- One appearance holds eight distinct phrases; split a long bed across two decks.
- A load needs the session tempo within 0.78-1.45 x the track's BPM two windows before it fires; the opening tempo
  must suit the first bed, not the first raw clip.
- Ableton's Kamoni Live Strip preset ships with Delay at 42% and a Saturator on; turn them off on every bus before a
  take, or Live echoes everything while the bounce stays clean.
- `fableton set bounce` stretches each stem on its own and restarts at every event beat, so stems that share a sound
  stop adding up to the record (0.6-2.1 dB low and hollow). Summing a deck's stems before stretching fixes it.
- The bounce ignores macro moves and volume events on raw clips; its tails are louder than Live's.
- "Live stopped" with no stop command in Live's log means the audio engine died: check the sound devices (Bluetooth
  headsets as input drop the rate to 24 kHz). Don't restart blind.
- A bounce can "succeed" with only a WAV header when the disk fills. Bounce folders run 270 MB to 1.2 GB; delete
  superseded ones and check `df -h` before a long bounce.
- `fableton set bounce` prints only "rc 1" when a raw clip's file is missing; run `bounce()` in-process for the
  traceback.
- A raw clip that replaces an appearance must carry that appearance's events.

## Reporting

- A clean log and a passing check say nothing about sound. Say "measured, not heard" and mean it.
- Give times, not window numbers, to someone listening.
- Send the real Live recording (the Resample clip's file) as well as the bounce; the bounce has no filters.
- An AI listening pass can find holes and gaps but misjudges clip lengths; verify with a loudness scan first.
