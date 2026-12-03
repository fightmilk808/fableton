# Measurements behind the design

## 1. Beat tracker: beat_this, not madmom, not librosa

- madmom 0.16.1 from PyPI does not import on Python 3.12 (`from collections import
  MutableSequence`). Building it needs Cython, numpy<2, setuptools<81 and
  `--no-build-isolation`, and it still fails. Dropped.
- `beat_this` (CPJKU, PyPI) installs cleanly next to torch and runs on CPU in about
  0.5 s per 30 s of audio, 2.5 s for 4 minutes, after an 8 s model load (77 MB
  checkpoint `final0`, cached under `~/.cache/torch/hub/checkpoints`). Use
  `File2Beats(checkpoint_path="final0", device="cpu", dbn=False)`; `dbn=True` needs madmom.
- Accuracy on generated references (kick, snare, hats, bass, chord stabs, with a pad
  intro): tempo from a least-squares line over beat times is 127.98 for 128, 123.88 for
  124, 139.91 for 140. Median beat interval alone is quantized to 20 ms frames (130.4 for
  128), so always fit.
- On a real 30 s clip the model switched metrical level mid-clip and a global line fit
  gave nonsense (60 vs 79). Rule: BPM = line fit over the longest contiguous run of beats
  whose intervals sit within 8 percent of the median interval.
- The model reports beats inside a synthetic pad intro, so "first downbeat" is the first
  model downbeat whose bar RMS reaches 50 percent of the track's median bar RMS, not the
  first downbeat it emits.
- Decision for Task 7: reference WAVs are generated musically (the pattern above), not as
  bare clicks. Tolerances: BPM within 1, first downbeat within 60 ms of the musical start
  (the generator knows it), key as generated.

## 2. Demucs on MPS: works

- `demucs 4.1.0`, `torch 2.14.1`, `torch.backends.mps.is_available() == True`.
- `python -m demucs -n htdemucs_ft -d mps -o <out> <file>`: 30 s clip 14 s steady state
  (38 s on first run, model download), 240 s clip 71 s, peak RSS 2.1 GB. No MPS fallback
  env needed. Output 44.1 kHz, 16-bit PCM, stereo, under `<out>/htdemucs_ft/<stem>/`.

## 3. Import formats: wav, m4a and mp3 all import

`create_audio_clip` accepted a 16-bit WAV, an AAC m4a and an MP3 of the same material
(2026-10-10, Live 12.4.6, empty set). Import of a 16 s file took well under a second; the
60 s command timeout is generous.

## 4. Warp behavior on import: Live snaps short files to a power of two beats

Measured in an empty set at 120 BPM, clips deleted afterwards:

| File | Length Live assigned | Implied tempo | Truth |
|---|---|---|---|
| 8 bars at 124 plus a 0.5 s tail (15.98 s) | 32 beats | 120.1 | 124 |
| exactly 8 bars at 124 (15.484 s) | 32 beats | 124.0 | 124 |
| exactly 4 bars at 124 | 16 beats | 124.0 | 124 |
| exactly 7 bars at 124 | 32 beats | 141.7 | 124 |
| 30 s real clip at 161.3 | 64 beats | 128.0 | 161.3 |
| exactly 8 bars at 161.3 (11.90 s) | 16 beats | 80.65 | 161.3 or 80.65 |
| exactly 16 bars at 161.3 | 32 beats | 80.65 | 161.3 or 80.65 |

Rule: a short clip gets the power-of-two beat count whose tempo lands nearest the session
tempo; warping is on by default with three warp markers; the loop brace spans the clip.
The API cannot move warp markers, so the clip length is not correctable after import.

Consequences, recorded as rulings:
- Decks load **exact 8-bar slices** (16-bit WAV, cut from the first sample of the phrase,
  padded with silence at the end of the file) of each stem, not the whole stem with a loop
  brace inside it. The slice's bar count is a power of two, so Live's snap lands on the
  track's own grid or its half or double, every one of which plays in time.
- Live's choice between straight and half time follows the same nearest-tempo fold as
  `fold_bpm`, so the UI's "8 bars" label is honest in both cases.
- Changing the loop phrase means importing the next slice (about 1.6 s for four stems).
- Tracks with no detected grid import whole and are labelled "no grid".
- `set_clip_loop` is no longer needed for a normal load; warp mode is still set to
  Complex Pro after import.

## 5. Mirror cost: every bridge call costs a flat 400 ms

- Measured against the live set: `get_session_info` 400 ms, `get_track_meters` 400 ms,
  a batch of 12 `get_track_info` 400 ms, a batch of 32 400 ms, 8 meters 398 ms. The cost
  is per round trip, not per command: the remote script hands work to Live's main thread
  with `schedule_message(0, ...)` and that scheduler ticks slowly.
- Consequences, recorded as rulings:
  - Poll at 2 Hz, one batch per poll (session_info, 32 get_track_info, 8 meters), not 8 Hz.
    The beat pulse is extrapolated locally from `current_song_time` and tempo between polls.
  - A launch reaches Live about 400 ms after the tap. With Live's clip quantize at 1 bar
    this is invisible unless the tap lands in the last 400 ms of a bar; the UI shows the
    pending state immediately and the mirrored state when Live confirms.
  - The 400 ms lives in the installed remote script, outside this repo. A patch to it is
    a separate decision and is not part of v1.
- `get_track_info` carries `playing_slot_index` and `fired_slot_index` per track, so the
  playing state per slot comes from that, no per-clip reads needed.

# Audio engine spike results (Task 1), 2026-10-12

Sections 6 to 8 continue the numbering of the engine spec's section 0. Section 7 records
the listening test. The Live Complex Pro references were not made (no contact with Live,
by instruction), so the listening set is Rubber Band only.

The numbers come from `backend/scripts/spike_engine.py` (throwaway, deleted in Task 9), run as
`uv run --project backend --frozen --with pedalboard --with sounddevice python
backend/scripts/spike_engine.py <command>`, so `pyproject.toml` and `uv.lock` are untouched:

- the timing tables and the callback figures come from `speed`, `sound` and `callback`;
- every stated fact about the call itself (option effects, output lengths, array shapes,
  input and output levels, the stretch time ratio between settings, device latencies as the OS
  lists them) comes from `probe`, which prints all of them in one run.

Two things below are marked **ad hoc**: they were seen by hand (`top` and `ps`; `du`) and are
not in the script. Rubber Band being built into the pedalboard 0.9.26 wheel is a packaging fact,
not a measurement.

## 6. Rubber Band speed: the R3 call as specified only just fits in 2 s; one setting makes it about 2.5x faster

- **Machine:** Apple M4 MacBook Air (fanless), 10 cores (4 performance, 6 efficiency), 24 GiB
  RAM, macOS 27.0 (build 26A428), Python 3.12.13, numpy 1.26.4, pedalboard 0.9.26,
  sounddevice 0.5.6.
- **The Mac was not idle.** **Ad hoc** (seen with `top` and `ps`, not in the script): Live was
  open (about 55 percent of a core), spotdl was downloading and other Claude sessions were
  running jobs. In the script's own readings the one-minute load average after each table row
  ranged from 5 to 36 across the runs; each table below gives its range. Read every time as "on
  a busy laptop"; the figure in brackets is the best of the repeats and is the nearest to a
  quiet machine.
- **Material:** two tracks, one 8-bar phrase each, all four stems, cut with `phrase_slice`
  exactly as the app cuts them. Track 5 (Work REMIX, 130.01 BPM, phrase 13 at 135.06 s,
  651,273 frames) and track 2 (16BIT - Skullcrack, 140.01 BPM, phrase 13 at 178.30 s, 604,757
  frames). RMS in dBFS for vocals, drums, bass, other (`probe`): -21.2, -21.5, -15.5, -27.4 on
  track 5 and -23.7, -18.6, -10.3, -24.9 on track 2, so every stem has content.

### The call

The three variants with every keyword spelled out at its pedalboard 0.9.26 default (the
signature is printed by `probe`, section 1). `probe` section 2 checks that each call is
bit-identical to the shorter call that produced the timing tables and the listening files, and
that the same call twice gives identical output (so the bit-identity tests below mean something).
A pitch shift goes in `pitch_shift_in_semitones` in the same call.

```python
# A: R3 default (the plain <stem>-<ratio>.wav files)
y = pedalboard.time_stretch(
    x, 44100, stretch_factor=ratio, pitch_shift_in_semitones=semitones,
    high_quality=True, transient_mode="crisp", transient_detector="compound",
    retain_phase_continuity=True, use_long_fft_window=None,
    use_time_domain_smoothing=False, preserve_formants=True)

# B: R3 short window (the -short files): A with use_long_fft_window=False
y = pedalboard.time_stretch(
    x, 44100, stretch_factor=ratio, pitch_shift_in_semitones=semitones,
    high_quality=True, transient_mode="crisp", transient_detector="compound",
    retain_phase_continuity=True, use_long_fft_window=False,
    use_time_domain_smoothing=False, preserve_formants=True)

# C: R2 (the -r2 files): A with high_quality=False
y = pedalboard.time_stretch(
    x, 44100, stretch_factor=ratio, pitch_shift_in_semitones=semitones,
    high_quality=False, transient_mode="crisp", transient_detector="compound",
    retain_phase_continuity=True, use_long_fft_window=None,
    use_time_domain_smoothing=False, preserve_formants=True)
```

- **Arrays** (`probe` section 5, same results for R3 and R2). `x` is float32 `(channels,
  frames)` and `y` comes back float32 `(2, n_out)`. Other inputs seen: `(frames, 2)` returns
  `(n_out, 2)`, bit-identical to the transpose of the `(2, frames)` result; a non-contiguous
  `(2, frames)` view works and gives the identical result; a mono array, 1-D or `(1, frames)`,
  comes back `(1, n_out)` and differs from channel 0 of the stereo result; float64 input raises
  `TypeError`. How pedalboard decides which axis is the channels was not probed. Always pass a
  float32 `(2, frames)` array.
- **`stretch_factor` is a speed factor, not a length factor** (`probe` section 4). 2.0 halves
  the length, 0.5 doubles it. So `stretch_factor = ratio = session tempo / track tempo`: the
  0.85 case plays 15 percent slower and gets longer. For 651,273 input frames the output is
  766,204 at 0.85, 692,844 at 0.94, 614,408 at 1.06 and 566,324 at 1.15.
- **Output length:** `n_out = floor(n / ratio + 0.5)` (round half up) in all 14 cases probed
  (both tracks' drums slices at 0.5, 0.85, 0.94, 1.0, 1.06, 1.15 and 2.0). At an exact half,
  which factor 2.0 gives (325,636.5 and 302,378.5), Python's `round()` rounds to even and would
  be one sample low. Task 4 still has to force each loop to exactly `bars × B` samples.
- **What the options do** (`probe` section 3; each result is "bit-identical to the same
  engine's default call in k of 8 cases", the cases being tracks 5 and 2, drums and vocals,
  ratios 0.85 and 1.15). Under R3 (`high_quality=True`), `transient_mode` (mixed, smooth),
  `transient_detector` (percussive, soft), `retain_phase_continuity=False`,
  `use_time_domain_smoothing=True` and `use_long_fft_window=True` are identical in 8 of 8, so they
  do nothing; `use_long_fft_window=False` differs in 8 of 8. Under R2 (`high_quality=False`),
  `transient_mode`, `retain_phase_continuity`, `use_time_domain_smoothing` and
  `use_long_fft_window` (either value) change the output in 8 of 8, and `transient_detector`
  does nothing. So "drums with crisp transients" is not a single setting: it means R3 with
  `use_long_fft_window=False`, or R2 with `transient_mode="crisp"` (its default). The listening
  set has both, for every stem.
- **The short window is different, and the listener has heard it: B is not good enough.** B produces a
  different result from A; pedalboard's docs say `use_long_fft_window=False` is crisper, but
  The listener rejected it (section 7). Speed, one stem alone (`probe` part 7: track 5
  drums at 0.85, the three variants interleaved, median of 3): A 0.77 s, B 0.30 s (2.5x faster),
  C 0.11 s (7.2x faster).
- **`preserve_formants`** defaults to `True`. pedalboard documents it as letting notes shift in
  pitch without substantially changing the pitch profile (formants) of a voice or instrument. It
  does nothing without a pitch shift (identical in 8 of 8 at 0 semitones, R3 and R2) and changes
  the output with a +2 semitone shift (differs in 8 of 8, both engines). The product shifts key
  in the same pass, so it will matter. I would keep `True` for all stems, the default, which is
  also what the `--semitones 2` timings ran with. That choice is **unlistened**: no pitch-shifted
  files were made, so neither value has been heard.
- **Workers:** use 4 threads for a four-stem load (`ThreadPoolExecutor(max_workers=4)`, one per
  stem). That is what was measured. More than 4 was not measured. When several decks are
  re-stretched, put all their stems through the same 4 workers rather than starting more.
- **R3 overshoots full scale on drums** (`probe` section 6). The drums slices peak at -0.14
  dBFS (track 5) and -0.64 dBFS (track 2). A comes out at +0.14 to +0.84 dBFS on track 5 and up
  to +2.28 dBFS on track 2 at 0.85. B peaks between -1.76 and +0.24 dBFS and C between -0.95
  and -0.22. A 16-bit loop file (engine spec section 3) would clip A's peaks. Task 4 must write
  float loops or leave headroom before the 16-bit write. The listening files are 32-bit float
  for this reason.

### Timings

Seconds, median of the repeats with the best repeat in brackets. "One stem" is the mean of the
four stems stretched alone. The other columns are wall time for all four stems, including
reading the slice and writing the 16-bit loop. Threads: `ThreadPoolExecutor(4)`. Pool: a warm
`ProcessPoolExecutor(4)` on the spawn start method; only file paths and numbers cross the
process boundary.

**R3 as specified (`high_quality=True`, everything else default), 5 repeats, load average 8 to 13:**

| track | ratio | one stem | four, one after another | four on threads | four in process pool |
|---|---|---|---|---|---|
| 5 | 0.85 | 1.42 (1.32) | 5.76 (5.36) | 1.89 (1.76) | 2.01 (1.88) |
| 5 | 0.94 | 1.15 (0.82) | 4.64 (3.32) | 1.43 (1.20) | 1.68 (1.56) |
| 5 | 1.06 | 0.84 (0.71) | 3.43 (2.89) | 1.09 (0.99) | 1.30 (1.27) |
| 5 | 1.15 | 0.89 (0.67) | 3.61 (2.72) | 1.09 (0.87) | 1.38 (1.23) |
| 2 | 0.85 | 0.84 (0.77) | 3.42 (3.11) | 1.36 (1.15) | 1.93 (1.41) |
| 2 | 0.94 | 0.97 (0.75) | 3.94 (3.03) | 1.28 (1.10) | 1.61 (1.35) |
| 2 | 1.06 | 0.74 (0.65) | 3.02 (2.63) | 1.04 (0.89) | 1.27 (1.17) |
| 2 | 1.15 | 0.66 (0.63) | 2.70 (2.57) | 0.92 (0.88) | 1.20 (1.18) |

The first R3 run (3 repeats) overlapped another session's job and the load average reached 23
to 36 on the track 2 rows. Those rows then took 1.3 to 4.4 s on threads (worst: ratio 0.85,
median 4.37 s, best 2.66 s) and 1.4 to 4.5 s in the pool; the track 5 rows, at load 10 to 14,
took 1.5 to 1.9 s on threads. Pitch shift in the same pass (`+2` semitones, load
5 to 9) did not make R3 slower in this run: 1.00 to 1.46 s on threads, 1.33 to 1.78 s in the
pool.

**R3 with `use_long_fft_window=False`, 3 repeats, load average 14 to 25:**

| track | ratio | one stem | four, one after another | four on threads | four in process pool |
|---|---|---|---|---|---|
| 5 | 0.85 | 0.57 (0.49) | 2.34 (2.06) | 0.59 (0.48) | 0.66 (0.60) |
| 5 | 0.94 | 0.45 (0.38) | 1.87 (1.59) | 0.60 (0.48) | 0.70 (0.57) |
| 5 | 1.06 | 0.34 (0.34) | 1.42 (1.42) | 0.44 (0.38) | 0.52 (0.49) |
| 5 | 1.15 | 0.33 (0.29) | 1.38 (1.21) | 0.37 (0.36) | 0.47 (0.43) |
| 2 | 0.85 | 0.51 (0.50) | 2.11 (2.05) | 0.60 (0.60) | 0.72 (0.67) |
| 2 | 0.94 | 0.46 (0.46) | 1.91 (1.90) | 0.58 (0.58) | 0.60 (0.59) |
| 2 | 1.06 | 0.44 (0.43) | 1.82 (1.77) | 0.55 (0.51) | 0.60 (0.54) |
| 2 | 1.15 | 0.43 (0.40) | 1.77 (1.67) | 0.54 (0.47) | 0.57 (0.56) |

**R2 (`high_quality=False`, `transient_mode="crisp"`), 3 repeats, load average 11 to 13:**

| track | ratio | one stem | four, one after another | four on threads | four in process pool |
|---|---|---|---|---|---|
| 5 | 0.85 | 0.20 (0.19) | 0.87 (0.82) | 0.26 (0.24) | 0.28 (0.27) |
| 5 | 0.94 | 0.17 (0.17) | 0.76 (0.75) | 0.22 (0.22) | 0.25 (0.24) |
| 5 | 1.06 | 0.21 (0.21) | 0.91 (0.89) | 0.27 (0.26) | 0.29 (0.29) |
| 5 | 1.15 | 0.23 (0.21) | 0.98 (0.92) | 0.30 (0.27) | 0.30 (0.29) |
| 2 | 0.85 | 0.19 (0.18) | 0.82 (0.78) | 0.25 (0.24) | 0.26 (0.24) |
| 2 | 0.94 | 0.16 (0.16) | 0.70 (0.69) | 0.23 (0.21) | 0.22 (0.22) |
| 2 | 1.06 | 0.20 (0.20) | 0.87 (0.86) | 0.27 (0.25) | 0.29 (0.28) |
| 2 | 1.15 | 0.19 (0.18) | 0.84 (0.78) | 0.23 (0.21) | 0.26 (0.24) |

### Threads or a process pool

- **`time_stretch` releases the GIL.** Four stems on four threads took 1/3.0 to 1/3.1 of the
  serial time for R3 (1/3.3 for the short window and for R2), against an ideal of 1/4. Threads
  run in parallel.
- The pool was slower than threads in every R3 row, by 0.1 to 0.6 s, and it costs a one-off
  1.3 to 1.6 s to spawn and warm four workers. Scaling beyond four workers was not measured.

### Rulings

- **Use threads** (`ThreadPoolExecutor`) for `stretch_many`, not a process pool.
- **Four-stem deck load under 2 s, R3 as specified: marginal.** It passes on a quiet machine
  (rows 0.92 to 1.89 s, the worst being 0.85 on track 5) and fails on a busy one (three of the
  four track 2 rows measured at load 23 to 36 took 2.1, 2.4 and 4.4 s). A 0.1 s margin is not a
  pass to build on.
- **R3 with `use_long_fft_window=False` passes with a 3x margin**, busy or not (worst row 0.60
  s). R2 passes with a 6x margin (worst 0.30 s). Neither is used: the listener chose
  take A, the R3 default (section 7).
- For scale, a tempo change that re-stretches all 8 decks (32 stems, eight rounds of four) is
  about 7 to 15 s with R3 default, 3 to 5 s with the short window and 1.8 to 2.4 s with R2. This
  is extrapolated from the tables, not measured, and the engine spec's "a few seconds" in
  section 4 only holds for the last two.

### Listening files

96 files under `data/spike/` (git-ignored; **ad hoc**: `du` showed 486 MB with the slices),
32-bit float WAV, 44.1 kHz stereo, from `spike_engine.py sound`. `track-5/` and `track-2/` each
hold, per stem (vocals, drums, bass, other) and ratio (0.85, 0.94, 1.06, 1.15):

- `<stem>-<ratio>.wav`: R3 as specified (`high_quality=True`, defaults).
- `<stem>-<ratio>-short.wav`: R3 with `use_long_fft_window=False`.
- `<stem>-<ratio>-r2.wav`: R2 with `transient_mode="crisp"`.

Every `-short` and `-r2` file differs from the default (checked per file, 64 of 64). The 8-bar
input slices are in `track-*/slices/phrase13-<stem>.wav`.

## 7. Rubber Band sound: take A, the R3 default, is the only one good enough

- **What was played:** six FLAC files (24-bit, 44.1 kHz stereo) in `data/spike/listen/`
  (git-ignored). For each of track 5 (Work REMIX, 130.01 BPM) and track 2 (16BIT - Skullcrack,
  140.01 BPM): the full mix slowed 6 percent (ratio 0.94), the full mix slowed 15 percent
  (ratio 0.85) and the drums alone slowed 15 percent (ratio 0.85). Each file plays three takes
  back to back with 0.75 s of silence between: A = call A (R3 default), B = call B (R3 short
  window), C = call C (R2); the calls are the code block in section 6. One gain per file, the
  same for all three takes, set so the file peaks at -1 dBFS. All of it with no pitch shift.
- **To whom, when:** the project's owner, 2026-10-12, answered at 01:56 MDT.
- **The question:** "which is the fastest take that still sounds good enough?" He had the
  speed numbers in front of him: four-stem load about 1.1 to 1.9 s for A and up to 4.4 s when
  the Mac is busy, 0.6 s at worst for B, 0.3 s for C (section 6).
- **The answer:** "a". Only take A is good enough. B and C are not.
- **No side-by-side with Live's Complex Pro.** The comparison in the engine spec's section 0
  (the same slices recorded from Live) needed recording through Live's Resample track in
  the owner's open Live set. That was ruled out, so this was an absolute judgement on the three
  Rubber Band settings, not "as good as Live". The takes were played in the fixed order A, B, C
  and labelled, not blinded.

Consequences, recorded as rulings:

- **Every stem is stretched with call A exactly as given in the code block in section 6, on 4
  threads** (`ThreadPoolExecutor(max_workers=4)` for a four-stem load). B and C are not used.
  Drums get no separate setting: under R3 the transient options do nothing at 0 semitones
  (section 6, `probe` part 3), and the short window, the one R3 setting that changes the output,
  was not good enough.
- **The 2 s deck-load target is met only on a quiet or moderately loaded machine.** Section 6:
  call A took 0.92 to 1.89 s for four stems on threads at load average 8 to 13, and 2.1, 2.4 and
  4.4 s in three rows measured at load 23 to 36. The listener chose A knowing this, so it is accepted,
  not a failure that stops the plan.
- **A tempo change is slow, and slower than the engine spec says.** It re-stretches every loaded
  loop: about 1 to 2 s per playing deck with call A, so about 4 to 8 s with four decks playing on
  a quiet machine and more when busy (extrapolated from the section 6 rows, not measured). The
  engine spec's section 4 says "a few seconds". An option for later, not built now: switch on a
  fast take first (B or C) and swap in A when it is ready.
- **Cached loops are written as 32-bit float WAV, not 16-bit.** R3 output overshoots full scale
  on drums (up to +2.28 dBFS at 0.85 on track 2, section 6), and a 16-bit file would clip. This
  overrides the 16-bit in the engine spec's section 3.
- **The pitch-shift path is unlistened.** The "do nothing" option results in section 6 were
  probed at 0 semitones only (plus the `preserve_formants` check at +2), and the listening had
  no pitch shift. Listen to the pitch-shifted path, with `preserve_formants`, when the stretch
  code is built.

## 8. Callback headroom: 512 frames passes

`spike_engine.py callback --seconds 600 --block 512 --device "MacBook Air Speakers"`, with the
script starting `python -m demucs -n htdemucs_ft -d mps` on track 2's source (267 s) back to
back for the whole run. The output was silent (the mix is multiplied by 0 before it is written).

- **Stream:** `sounddevice.OutputStream`, 44.1 kHz, 2 channels, float32, blocksize 512
  (deadline 11.61 ms), `latency="low"`, on the built-in MacBook Air Speakers (device rate 48
  kHz, so CoreAudio converts; reported latency 43.1 ms). That was chosen over the default output
  because its device buffer is shorter, so it is the stricter test: the OS lists the default
  low output latency as 30.2 ms for the speakers and 161.3 ms for the default output, AirPods
  Max (`probe` section 8, which only lists devices and plays nothing). The run itself opened the
  speakers only.
- **Callback work:** 32 distinct real 8-bar stem loops in RAM (2 tracks x 4 phrases x 4 stems,
  148 MiB, all cut to 604,757 frames). Per block: each loop times a stem gain, summed into 8
  decks, a peak per deck, a deck gain ramp, a master sum, then x 0 into the output. No
  allocation in the callback. It does not include loop switching, fades, command handling or
  recording, so the real mixer will cost more.
- **Load:** 5 Demucs separations started; 4 finished (120, 126, 142 and 130 s each) and the
  fifth was stopped at the end. The load average ranged 3 to 16 over the run. Live was open
  and other sessions were working.

| block | callbacks | underruns | DAC-time gaps > 1.5 blocks | mean | median | p99 | p99.9 | worst | over 50% of deadline | over deadline |
|---|---|---|---|---|---|---|---|---|---|---|
| 512 | 51,721 in 600.6 s | 0 | 0 | 0.345 ms | 0.318 ms | 0.850 ms | 2.357 ms | 6.262 ms (54% of deadline) | 1 | 0 |

- "Underruns" counts callbacks with `status.output_underflow` set: none. Because PortAudio
  only raises that flag when CoreAudio reports an overload, the run also checked the output
  DAC timestamps for a skipped block (none) and the callback count against the clock (51,721
  against 51,732 expected, the difference being the start-up and stop).
- Every callback was 512 frames. A 20 s trial run of the same script before it had the same
  result (0 underruns, worst 3.1 ms).
- **Ruling: 512 passes with zero underruns; no rerun at 1024.** The mean cost is 0.35 ms
  against 11.6 ms, so the risk is scheduling, not arithmetic: the worst callback (6.3 ms) was
  a hiccup, not compute. Not tested here: stretching on all cores while the stream runs (in the
  design the stretch is in the backend process, not the engine's).

## 9. Rubber Band timing: call A misses the ratio it is given by up to 0.2 percent and bends on long loops, so each stretch is corrected by a measured resample

**Sections 6 and 7 checked lengths and sound, not timing.** Section 6 recorded that the output has
`floor(n / ratio + 0.5)` frames and section 7 was a listening test at ratios 0.85 to 1.15; neither
looked at where the content lands inside the loop. Task 4 found that it lands in the wrong place:
loops stretched with call A drift off the grid along their length, by up to 22 ms by the last beat
of 8 bars and up to 45 ms by the last beat of 16 (table 1). Two decks at different ratios would
flam, and the loop would jump at its wrap. Ruled on 2026-10-12: that is not acceptable, so the
click test's limit of 88 samples (2 ms) stands, call A stays the stretcher, and the stretch is
corrected. The review of that fix the same day, and the measurements that followed it, found more,
all below: the loop's start needs audio before it, the 6 s probe was too short for one ratio in
73, the correction is not enough for a call to Rubber Band longer than 2^21 input frames, and a
join between two pieces of a loop that long dipped in level. A second review found that with a
pitch shift the timing steps before 2^21 at some ratios, about 1.5 x 2^20 frames into a call, and
the scan made for that found a step at 2^20 as well.

- **Machine:** the machine and versions of section 6 (Apple M4 MacBook Air, pedalboard 0.9.26,
  numpy 1.26.4) plus soxr 1.1.0. It was not idle (Live and other sessions were open); the load
  average was not recorded for these runs, so read every time as "on a busy laptop".
- **Probes:** throwaway scripts in the session scratchpad, not in the repo. The figures below are
  from them; what is kept is `backend/tests/test_stretch.py`, whose grid test fails for the 16-bar
  row, for the 32-bar row (pieces off) and for the slowest ratio (head pre-roll off), whose
  sustained-audio test fails for the old 93 ms fade, whose ramp test fails for a join with no fade
  at all, and whose shifted long-loop test fails when a pitch-shifted loop of 1.69 M frames goes to
  Rubber Band in one call.
- **Material and measure:** a click train (a 200-frame decaying noise burst on every beat at the
  track's tempo, mono copied to both channels), `bars` bars long, stretched with call A from the
  track's tempo to the session tempo. Each click's start is the first frame in its window to reach
  30 percent of the window's peak (checked against 10 and 60 percent, the energy centroid and the
  peak on pitch-shifted clicks: similar wander in all five). A line is fitted to the clicks,
  output frame = slope x input frame + intercept. The **slope error** is the fitted slope times the
  requested stretch factor, minus 1, in parts per million: 0 is exact, positive is slow (content
  arrives late). The **worst click** is the largest distance of any click from its beat on the
  grid, in samples.

### What Rubber Band does

- **The realised ratio is a staircase.** With the requested stretch factor swept in steps of 0.0001
  around 1.032, the realised ratio is the same 1.031873 for every request from 1.0322 to 1.0339 and
  then the same 1.036001 from 1.0340: a step about 0.4 percent wide. Across 0.78 to 1.30 (steps
  of 0.005) the slope error is a sawtooth of plus and minus 2000 ppm, rising as the request rises
  within a step and dropping at each step. So Rubber Band R3 can only realise one of a discrete set
  of ratios, 0.4 percent apart, and rounds the request to one of them. I did not read its source;
  integer hop sizes would fit. Pedalboard then cuts or pads the result to `floor(n / ratio + 0.5)`
  frames, which hides it: the length is right and the content is stretched by the wrong amount.
- **Table 1, call A with no correction, and the shipped stretch** (8 bars of clicks from the
  track's tempo to 128 BPM, formants off; the "16 bars" columns are the same ratio at 16 bars;
  "before" is plain call A, "after" is `stretch_loop` as shipped):

| track -> session | requested factor | slope error (ppm) | start offset (frames) | worst click before, 8 bars | before, 16 bars | after, 8 bars | after, 16 bars | pitch error (cents) |
|---|---|---|---|---|---|---|---|---|
| 100 -> 128 | 1.2800 | -1432 | +9 | 923 | 1838 | 36 | 36 | +2.46 |
| 110 -> 128 | 1.1636 | +462 | +3 | 311 | 597 | 17 | 22 | -0.81 |
| 120 -> 128 | 1.0667 | +1515 | +8 | 964 | 1982 | 11 | 11 | -2.63 |
| 124 -> 128 | 1.0323 | +368 | +4 | 245 | 484 | 11 | 11 | -0.64 |
| 127 -> 128 | 1.0079 | -3 | +1 | 4 | 5 | 2 | 4 | 0.00 |
| 128 -> 128, +3 semitones | 1.0000 | +1252 | -29 | 782 | 1585 | 17 | 18 | -2.16 |
| 132 -> 128 | 0.9697 | +972 | -5 | 619 | 1265 | 4 | 4 | -1.69 |
| 140 -> 128 | 0.9143 | +233 | -13 | 136 | 300 | 11 | 12 | -0.41 |
| 160 -> 128 | 0.8000 | -4 | -49 | 78 | 84 | 27 | 27 | +0.01 |

  The 127 -> 128 and 160 -> 128 rows happen to sit on a step, which is why their drift is small
  (160 -> 128 still starts 49 frames early). The start offset is where input frame 0 lands.
- **It does not depend on the material or the length** (up to 16 bars, but see the next point).
  Noise bursts over digital silence, with a -70 or -50 dB noise floor, kick-like bursts and the
  `tests/refaudio.py` kit all gave 7.5 to 7.7 samples per beat at 124 -> 128. The slope error at 8
  and 16 bars agrees to within 7 ppm on all nine rows; at 2 bars it differs by up to 240 ppm, so a
  probe must be several seconds long.
- **It is deterministic.** Two runs of the same call gave bit-identical output (3 of 3 checked).
- **A pitch shift changes it, a lot.** Slope error in ppm (8 bars, energy-centroid detector):

| track -> session | 0 semitones | +3 | -3 | +7 |
|---|---|---|---|---|
| 124 -> 128 | +370 | +950 | +1564 | -1839 |
| 120 -> 128 | +1520 | -1222 | +2152 | +1354 |
| 100 -> 128 | -1426 | -1420 | -2012 | -728 |
| 140 -> 128 | +230 | +226 | +778 | -1195 |
| 128 -> 128 | -1 | +1246 | -1758 | +1116 |

  So the correction is keyed on the ratio and the shift together. The formants setting
  (section 10) changes it a little too: slope error by up to 31 ppm and the start by up to 19
  frames in all 28 shifted combinations tried (7 ratios, 4 shifts), identical in all 7 unshifted,
  so the key includes it whenever there is a shift.
- **It bends on long inputs: at 0 semitones, 2^21 = 2,097,152 input frames into a call, at some
  ratios** (with a pitch shift it can be sooner: the next point). The
  straight line holds and then the realised ratio jumps one step (about 0.4 percent) and the
  content starts to drift off it. Raw call A on a click train 4 million frames long (the
  accumulated error against the ideal position, in frames, every 0.4 M input frames): at ratio 1.05
  it climbs 12, 664, 1313, 1979, 2630, 3293 and then falls, 2779, 2589, 3038, 2157; at 0.85 it
  falls to -4100 and comes back to -2811. At 1.0667 and at +3 semitones it was still climbing at
  3.6 M (5265 and 4471). **The 2^21 was found in review** (clicks every 0.1 s; the line holds to
  the click at 2.090 M and is left from 2.104 M at 1.05 and at 0.74, and moving the content 30,000
  frames later gives the same place). I first put the start of the bend at 1.85 M frames; that
  came from asking for a deviation of 40 frames from a line fitted to the first 0.6 M frames, which
  is inside the wander at some ratios, and it was wrong. My own check, with clicks every 4410
  frames to 3.1 M, a line fitted to 0.3 M to 2.0 M (below the boundary, not extrapolated from the
  start) and the deviation measured beyond it:
  - Ratio 1.05: noise floor of the line below 2.0 M 7 frames; the deviation stays within 6 frames
    through the click at 2.095 M and then reads -19, -31, -46, -64, -82, -100 ... (about -18 frames
    a click, the 0.4 percent step) from the click after 2.099 M; 2^21 falls between those two
    clicks. At 0.74, noise floor 22 frames: 0 at 2.095 M, -3 at 2.099 M, then +65, +135, +205, ...
    from 2.104 M.
  - The same with the content moved 30,000 frames later: the departure is at the same place.
  - Scan of 37 ratios (0.70 to 1.42 in steps of 0.02), all at 0 semitones: three bend at the
    first step, with the hinge fitted at 2,095,500 (0.74), 2,096,000 (0.92) and 2,093,500 (1.40),
    all within one click of 2^21, where 1.05, which is not one of the 37, bends in the click
    reading above. None of the 37 leaves its line before it:
    the noise floor of the line below 2.0 M is 0 to 51 frames on every one. Others (0.94, 1.18,
    1.36) hold the line past 2^21 and leave it at about 2.64 to 2.67 M, so more steps lie further
    out; at 0 semitones a call kept under 2^21 never reaches them.
  - Raw call A is not broken there; Rubber Band is evidently keeping the long-run average exact
    by moving between the two neighbouring steps, which a straight line cannot follow. It is the
    input of the call that counts, head pad and tail pad included. A 16-bar slice of a track under
    about 83 BPM (169,344,000 / BPM frames), and every 32-bar slice under 167 BPM, can reach it.
    One did: a 16-bar slice landing on 32 session bars at ratio 1.05 had clicks 49 to 60 of 64
    drifting early by 165 frames per click, and the last was **2050 samples out**. So at 0
    semitones `stretch_loop` never gives Rubber Band more than 2^21 - 8192 frames in one call.
- **With a pitch shift it can bend sooner: about 1.5 x 2^20 = 1,572,864 input frames into a call
  at some ratios, and about 2^20 = 1,048,576 at a few.** The first was found in the second review:
  the 2^21 above was measured at 0 semitones only, the fix that followed it let one call run to
  2^21 whatever the shift, and a pitch-shifted loop of 1.69 M frames (16 bars at 100 BPM) came out
  447 samples off at -7 semitones. The scan made for it: raw call A, with formants and without, a
  click every 4410 frames over 2.6 M input frames, and a line fitted to the clicks from 0.1 M to
  1.0 M (below every step found). The wander band is 1.5 times the largest deviation from the line
  inside the fitted range, and at least 40 frames; a pair leaves its line at the first click
  outside the band that stays outside for the next 150,000 frames (so up to 2.45 M can be seen).
  - Table 3, the 8 ratios and 11 shifts the scan was asked for: the input frame of that click, in
    millions (the earlier of the two formants settings; they leave at the same step, at most 5
    clicks apart). A dash is a pair still on its line at the end; bold is one that leaves before
    2^21. The last column is the control:

| ratio | -12 | -7 | -5 | -4 | -3 | -1 | +1 | +3 | +5 | +7 | +12 | 0 st |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.71 | - | - | **1.579** | - | - | - | - | - | - | - | - | - |
| 0.75 | - | 2.104 | - | - | - | **1.583** | - | - | - | - | - | - |
| 0.85 | - | 2.104 | - | - | - | **1.579** | - | 2.108 | - | - | - | - |
| 0.95 | 2.143 | **1.579** | - | - | - | - | - | - | - | - | - | - |
| 1.05 | **1.623** | **1.605** | - | - | 2.108 | - | - | - | - | - | - | 2.108 |
| 1.15 | 2.170 | - | 2.134 | - | - | 2.108 | - | - | - | - | - | - |
| 1.28 | **1.663** | **1.618** | - | - | - | - | - | - | 2.112 | - | - | - |
| 1.40 | **1.676** | 2.156 | 2.148 | **1.623** | - | - | - | - | - | - | - | 2.126 |

  - Ten of the 48 downward pairs leave before 2^21 and none of the 40 upward ones; eleven more
    (two of them upward) leave at 2^21, as 1.05 and 1.40 do at 0 semitones. The click in the table
    comes after the step itself, later the wider the band, and the band widens with the shift
    (the largest deviation inside the fitted range is 51 frames at 0 semitones, 58 at 1, 86 at 3,
    106 at 4, 117 at 5, 139 at 7 and 229 at 12). A hinge fitted to each curve that leaves puts the
    step at 1,568,470 to 1,575,570 frames for the ten bold cells (8,000 to 105,000 frames before
    the curve's first click outside its band) and at 2,093,570 to 2,098,980 for the other eleven.
    On the cleanest pair (0.95 at -7 without formants, where the largest deviation inside the
    fitted range is under 1 frame) the click at 1,569,960 is on the line and the click at
    1,574,370 is 18 frames off it, then about 22 more with every click; 1.5 x 2^20 falls between
    those two clicks. From the step the rate is off by 3,933 to 5,525 ppm, and just before 2^21,
    where it returns, the content is 1,986 to 2,889 frames out.
  - Two more scans, with call A without formants (the setting moved no step in table 3): the
    same 11 shifts at 19 other ratios (0.70 to 1.42 in steps of 0.04) and at 16 more (0.72 to
    1.40 in steps of 0.04, less 1.28 and 1.40, which table 3 has), and 9 more shifts (-10, -9,
    -8, -6, -2, +2, +4, +6, +9) at the 8 ratios of table 3. With table 3 that is 545 pairs: 43
    ratios, 20 shifts, 298 pairs downward and 247 upward. Where each first leaves its line:

| first step, about | pairs of 545 | upward ones | step fitted at (frames) | rate after it (ppm) |
|---|---|---|---|---|
| 2^20 = 1,048,576 | 9 | 0 | 1,044,810 to 1,048,140 | 4,482 to 6,708 |
| 1.5 x 2^20 = 1,572,864 | 34 | 1 | 1,567,650 to 1,575,980 | 3,503 to 6,650 |
| 2^21 = 2,097,152 | 62 | 8 | 2,090,950 to 2,122,540 | 3,051 to 6,382 |
| none up to 2.45 M | 440 | 238 | | |

  - The nine at 2^20: 0.70 at -12, 0.71 at -9, 0.80 at -7, 0.80 at -3, 0.82 at -7, 0.85 at -8,
    0.90 at -12, 1.18 at -12 and 1.32 at -7. Just before 1.5 x 2^20 their content is 2,264 to
    3,455 frames out. On the cleanest of the first four found (0.82 at -7) the eight clicks from
    1,018,710 to 1,049,580 are within 19 frames of the line and the next three read 22, 40 and 59.
    The one upward pair that leaves before 2^21 is 1.20 at +1, at 1.5 x 2^20.
  - By shift, the pairs that leave before 2^21, of those scanned: -12: 15 of 43; -10: 2 of 8;
    -9: 1 of 8; -8: 1 of 8; -7: 6 of 43; -6: 0 of 8; -5: 2 of 43; -4: 5 of 43; -3: 3 of 43;
    -2: 0 of 8; -1: 7 of 43; +1: 1 of 43; and none of the 204 pairs from +2 to +12.
  - **None of the 545 leaves its line before 2^20**: the earliest step fitted is at 1,044,810
    frames (0.70 at -12) and the earliest click outside a band is at 1,053,990. No departure was
    a slow drift: every one has a rate over 3,000 ppm. So the steps seen sit at about 2, 3 and 4
    times 2^19 = 524,288 frames (and 5 times, the 2.64 to 2.67 M of the point above), and none
    at 2^19 itself.
  - Table 4, what a step does to a loop and what holding the calls does about it: the shipped
    `_stretch`, call A without formants, a click every 11,025 frames, worst click in samples.
    "One call" is the stretch as it was before this scan; 1,444,384 frames is the size of a call
    in the first version of the pieces, and the size the second review checked:

| loop (frames) | ratio, shift | first step | one call | calls held to 1,444,384 | calls held to 2^20 - 8192 (shipped) |
|---|---|---|---|---|---|
| 2,031,937 | 1.05, -7 | 1.5 x 2^20 | 2268 | 85 (2 pieces) | 87 (3 pieces) |
| 2,031,937 | 0.95, -7 | 1.5 x 2^20 | 2423 | 54 (2 pieces) | 54 (3 pieces) |
| 2,031,937 | 1.28, -7 | 1.5 x 2^20 | 1994 | 135 (2 pieces) | 129 (3 pieces) |
| 2,031,937 | 1.40, -4 | 1.5 x 2^20 | 1873 | 110 (2 pieces) | 109 (3 pieces) |
| 2,031,937 | 1.05, 0 st | 2^21 | 37 | 37 (no shift: one call) | 37 (no shift: one call) |
| 1,400,000 | 0.70, -12 | 2^20 | 2426 | 2426 (one call) | 100 (2 pieces) |
| 1,400,000 | 0.82, -7 | 2^20 | 1911 | 1911 (one call) | 48 (2 pieces) |
| 1,400,000 | 0.90, -12 | 2^20 | 2224 | 2224 (one call) | 145 (2 pieces) |
| 1,400,000 | 1.18, -12 | 2^20 | 2070 | 2070 (one call) | 262 (2 pieces) |
| 1,400,000 | 1.05, -7 | 1.5 x 2^20 | 85 | 85 (one call) | 85 (2 pieces) |
| 1,300,000 | 0.80, -3 | 2^20 | 1226 | 1226 (one call) | 5 (2 pieces) |
| 1,300,000 | 0.80, -7 | 2^20 | 1379 | 1379 (one call) | 33 (2 pieces) |
| 1,300,000 | 1.32, -7 | 2^20 | 1238 | 1238 (one call) | 158 (2 pieces) |
| 1,300,000 | 0.85, -8 | 2^20 | 1410 | 1410 (one call) | 67 (2 pieces) |
| 1,300,000 | 0.71, -9 | 2^20 | 1563 | 1563 (one call) | 42 (2 pieces) |
| 1,003,921 | 0.70, -12 | 2^20 | 118 | 118 (one call) | 118 (one call) |
| 1,003,921 | 0.82, -7 | 2^20 | 46 | 46 (one call) | 46 (one call) |
| 1,003,921 | 0.90, -12 | 2^20 | 154 | 154 (one call) | 154 (one call) |
| 1,003,921 | 1.18, -12 | 2^20 | 262 | 262 (one call) | 262 (one call) |

  - 2,031,937 frames is the largest loop that goes in one call at 0 semitones, 1,400,000 the
    largest whose call is within 1,444,384 frames, 1,300,000 about the 16 bars of a track at 130
    BPM, and 1,003,921 the largest that goes in one call with a shift now. Holding a shifted call to
    1,444,384 frames keeps it under 1.5 x 2^20 but not under 2^20, and leaves the nine pairs that
    step at 2^20 between 1,226 and 2,426 samples out, a shift of -3 at ratio 0.80 among them. Held
    under 2^20 the first four read what the largest one-call loop reads at the same pair (the last
    four rows), which is the wander of a shift that size and not a step.
  - **So with any pitch shift, up or down, `stretch_loop` never gives Rubber Band more than
    2^20 - 8192 = 1,040,384 frames in one call.** The audio that is kept ends a tail pad (8192
    frames and 2 percent of the piece) before the end of its call: for the largest one-call loop
    it ends 1,012,113 frames in, 32,697 short of the earliest step fitted. Upward shifts get the
    same limit as downward ones: only one upward pair in 247 left its line before 2^21, but one
    is enough, and it is not known which ratios do.

### What was tried

- **Ask for a corrected factor: no.** The request is multiplied by the measured error and the
  stretch measured again. Because the realised ratio is constant across a step, the request either
  stays on the same step and nothing changes, or crosses to the next step and overshoots by about as
  much the other way. Worst click after one correction, 8 / 16 bars: 100 -> 128 923 / 1838 became
  2040 / 2972; 120 -> 128 964 / 1982 became 1639 / at least 3000 (the search window); +3 semitones
  782 / 1585 became 1725 / at least 3000; the other six rows were unchanged to the sample. Nothing
  came near 44.
- **Ask for the realised ratio itself (1 / the probe's slope), so there is no error to accumulate:
  partly.** On 3.5 M frames it removed the bend and cut the local error to 45 to 220 ppm at 1.05,
  1.0667, 0.9697 and 1.0323, but not at 1.28 or 1.33 or at +3 semitones, and it needs a second
  probe to measure what is left. Not used.
- **Pad, stretch at the plain ratio, resample, cut: yes, shipped.** The loop goes to Rubber Band
  with **its own tail in front of it (8192 frames) and its own head behind it (2 percent of the
  loop plus 8192 frames)**, as it plays when it wraps. It is stretched once with the settings of
  its stem (section 10) at the plain ratio (`frames / n_samples`, rounded to 9 places, which is
  also the cache key). The result is resampled with soxr (`VHQ`) by `n_samples / (frames x
  slope)` with the slope measured for that ratio, shift and settings, which is within 0.2 percent of
  1, and the loop is cut out of the middle, starting `shift` frames in. soxr places frames
  exactly (an impulse at frame 350,000 came out at 349,475 for a rate of 0.9985, the exact figure)
  and takes 37 ms for 700,000 stereo frames. The first version padded with silence behind the loop
  only; audio on both sides is better than that because the start-up of the stretch, the dip of
  up to 5 dB it leaves over the last 10 ms, and the zeros a negative start used to put in front of
  the loop all fall on audio that is cut away.
- **Head pre-roll** (0 semitones, 37 ratios from 0.70 to 1.42, 8 bars, 9 s probe; worst click in
  samples): 0 frames 142 (4 of the 37 over 88, all slow-down ratios 0.70 to 0.76: the start-up
  of Rubber Band puts the first clicks out and the line is fitted against them); 2048 frames 45;
  4096 frames 55; **8192 frames 48**; 16384 frames 49. 2048 would do; 8192 is the same size as
  the tail pad and costs 1.2 percent of a stretch.
- **The measurement** is a probe: a click train 9 s long (clicks every 6000 frames, 67 of them in
  the part that counts, with the train going on for 8192 frames before it and 16,130 after, the
  padding of a loop that long, so it is shaped like a loop with its own audio around it), stereo,
  stretched with the same settings at the same ratio and shift. Click starts are found in two
  passes (a wide window, a line, a narrow window on the line), the slope is the least-squares line
  and the start is the middle of the clicks' errors about it. A probe is measured once per process
  for each (ratio rounded to 9 places, semitones, formants setting when there is a shift) behind a
  lock: four stems asked at once share one probe.
- **Probe length** (0 semitones, 73 ratios from 0.70 to 1.42, 8 bars, head 8192; worst click in
  samples, then the 95th percentile):

| probe | worst | p95 |
|---|---|---|
| 6 s, clicks every 4000 | 121 (at 1.33; the only ratio over 88) | 49 |
| **9 s, every 6000** | **49** | **48** |
| 12 s, every 6000 | 55 | 43 |
| 15 s, every 8000 | 57 | 43 |

  At 1.33 the sawtooth wander of Rubber Band (plus and minus 60 frames over a period of a few
  seconds) is large enough that a 6 s probe, two or three periods, reads the slope 190 ppm out.
  The click spacing is wider for the longer probes so the first detection window, which is 0.4
  of the spacing wide each way, still holds the last click (`PROBE_FRAMES x MAX_RATIO_ERROR` must
  stay under `0.4 x PROBE_SPACING`; the module asserts it).
- **A bad probe does not stop a loop.** Three bounds, each at least 1.5 times the largest value in
  418 legitimate probes (19 ratios from 0.70 to 1.42, 11 shifts from -7 to +7, formants on and
  off): the ratio error under 0.004 (largest seen 0.0026), the spread of the clicks' errors about
  the line under 600 frames (largest 292, at -7 semitones), the start within 500 frames of where
  the request puts it (largest 197); and at least 90 percent of the clicks must be found. A probe
  that fails or breaks a bound is not kept: the loop is stretched with no correction (the
  behaviour before any of this, so up to 2000 frames out at 16 bars) and a warning is logged.
- **Long loops are stretched in pieces, only when one call cannot hold them.** A call is the head
  pad (8192 frames), the piece and the tail pad (2 percent of the piece plus 8192), and it must
  stay 8192 frames under the first step it could meet: at most 2^21 - 8192 = 2,088,960 frames at 0
  semitones (`MAX_CALL_FRAMES`) and 2^20 - 8192 = 1,040,384 with any pitch shift
  (`MAX_SHIFTED_CALL_FRAMES`). So a loop goes in **one piece up to 2,031,937 frames (46.1 s) at 0
  semitones and up to 1,003,921 frames (22.8 s) with a shift**. In tempo that is only
  approximate (a slice of 16 bars is about 169,344,000 / BPM frames): without a shift a 16-bar
  slice goes in one piece from about 83.3 BPM up, 8 bars from about 41.7 and 32 bars from about
  166.7; with a shift a 16-bar slice from about 168.7 BPM up, 8 bars from about 84.3, and 32 bars
  never. (The first version cut at 1.4 M frames whatever the shift, which is any 16-bar slice
  under 121 BPM; that put a join into unshifted loops that did not need one and, table 4, was not
  low enough for shifted ones.) Beyond that the
  loop is cut into the fewest equal pieces whose calls fit, counting how far a join may move
  (half a second) and the audio a piece goes on for past it, which depends a little on the ratio:
  at ratio 1.05, 2 pieces up to 3,975,202 frames (90 s), 3 up to 5,962,803 and 4 up to 7,950,404
  at 0 semitones, and 2 pieces up to 1,919,170 frames (43.5 s), 3 up to 2,878,755 and 4 up to
  3,838,340 with a shift. Each join is moved to the quietest stretch of the length of its fade within half
  a second of where it would fall; each piece is stretched with the loop's own audio on both
  sides of its ends; the piece that ends and the piece that begins fade out and in over the same 220
  output frames, so no frame is covered twice or not at all (a test makes a steady signal go through
  with one fade a frame out and it moves by 4e-3).
- **The join, measured on real audio** (the 16-bar slices in `data/stems/`: track 5 phrases 6 and 8,
  track 2 phrases 4, 10 and 12, all four stems, read only; each forced into 3 pieces, at ratios 1.05
  and 0.85, so 80 joins per fade; each fade with its join at the quietest spot for its own length).
  The deviation is the level of the joined output against the louder of the two unfaded pieces over
  the same frames, in 40 ms and 10 ms windows stepped 2.5 ms across plus or minus 60 ms of the
  join: negative is a dip, positive a bump. The step is the largest jump between neighbouring
  frames within 10 ms of the join, against the larger of the pieces' own:

| fade | 40 ms: median dip | worst dip | worst bump | 10 ms: median dip | worst dip | worst bump | worst step |
|---|---|---|---|---|---|---|---|
| 93 ms, sum to one (the first version) | -2.59 | -9.19 | +0.15 | -3.94 | -19.61 | +0.01 | -0.33 |
| 93 ms, equal power | -0.94 | -8.91 | +2.95 | -1.99 | -13.18 | +2.98 | +2.57 |
| 20 ms, equal power | -0.53 | -5.83 | +2.26 | -1.43 | -13.55 | +2.64 | +2.32 |
| **5 ms, sum to one (shipped)** | **-0.54** | **-5.93** | **+1.69** | **-1.28** | **-11.68** | **+0.92** | **0.00** |
| 5 ms, equal power | -0.51 | -5.91 | +1.73 | -1.17 | -11.68 | +2.13 | +0.22 |
| 20 ms, sum to one | -0.76 | -6.26 | +1.77 | -2.60 | -13.55 | +0.28 | +0.22 |
| 40 ms, equal power | -0.58 | -5.29 | +2.24 | -1.46 | -11.69 | +2.92 | +2.34 |

  All dB. The two pieces are not in phase with each other: over the 80 joins the correlation
  between them over 40 ms has a median of +0.01 to +0.09 and is negative in 29 to 38 of 80 (the
  review found the same, +0.04 and 25 of 55), so a sum-to-one fade of two uncorrelated signals
  falls 3 dB at its middle, and the 93 ms fade the first version used cost a median of 2.6 dB.
  Of the four fades asked for (93 ms sum to one, 93 ms equal power, 20 ms equal power, 5 ms sum to
  one) the 5 ms sum-to-one has the smallest worst case over both windows, 5.9 dB in 40 ms windows
  and 11.7 in 10 ms (the other three: 5.8 to 9.2 and 13.2 to 19.6), with bumps up to 1.7 dB, where
  the equal-power fades bump up to 3.0 dB; 5 ms equal power is level with it on dips but bumps up
  to 2.1 dB. On the bass and other stems alone (40 joins) it is the same: median dip
  0.48 dB in 40 ms windows, worst 5.74; the 93 ms fade 2.26 and 9.19. What is left is not the
  fade: the worst dips are joins through a note onset, where the two pieces disagree in time by
  Rubber Band's wander, and the same joins give the same worst dip for every short fade.
  A 5 ms fade does not click by this measure (its largest step is no larger than the pieces').
  Real bass and pad loops stretched 1.05 and joined (the listening files in
  `data/spike/listen-join/`) read, against the same loop in one piece, a worst of -2.3 dB (bass)
  and -0.25 dB (other) in 40 ms windows across the join. **Still unlistened.**

### The guarantee, and what is left

- **At 0 semitones every click is within 88 samples, at any ratio `session_bars` can produce
  (0.707 to 1.414), for slices of 8, 16 and 32 bars, including a 16-bar slice that becomes 32
  session bars.** Measured worst, 0 semitones, ratios 0.70 to 1.42: 49 (8 bars, 73 ratios), 57
  (16 bars on 16, 37 ratios), 63 (16 bars on 32, 37 ratios) and 71 (32 bars on 32, 37 ratios), none
  over 88, so **71 at the worst**. The long rows read higher than the short ones because a piece
  can now be 2.0 M frames, and the slope the 9 s probe reads weighs more over a longer piece. The
  nine cases of the grid test, which pins 88, read 7 (124 -> 128), 11 (120 -> 128), 36 (100 -> 128),
  11 (140 -> 128), 33 (179 -> 128), 43 (92 -> 128), 11 (120 -> 128 at 16 bars), 21 (16 bars on 32 at
  ratio 1.05, in two pieces) and 21 (124 -> 128 at +3 semitones).
- **With a pitch shift the guarantee is not given.** A shifted call is kept under 2^20 input
  frames, so it meets no step (table 4). What is left is Rubber Band's own wander about
  a straight line (a sawtooth of plus and minus 20 frames from its hop quantisation at 0 semitones,
  growing with the size of the shift, and worse downward). The resample adds none (the rms of the
  click errors is the same before and after it). A straight-line correction cannot remove it, and
  the wider the wander, the less sure the slope the 9 s probe reads through it, an error that
  grows with the length of a piece. The
  measured worst, 8 bars, ratios 0.70 to 1.42 (19 to 37 of them), worse of formants on and off
  (each of these loops is one call of under 1.0 M frames, so the limit on shifted calls does not
  touch them):

| shift | worst click | ratios over 88 |
|---|---|---|
| 0 | 49 (73 ratios) | 0 |
| +1 / -1 | 39 / 65 | 0 / 0 |
| +2 / -2 | 66 / 73 | 0 / 0 |
| +3 / -3 | 63 / 90 | 0 / 1 (ratio 1.41, table 2; the 37-ratio sweep's worst was 88) |
| +5 / -5 | 63 / 119 | 0 / 5 of 19 |
| +7 / -7 | 70 / 263 | 0 / 10 of 19 |

  Table 2, the nine ratios the review asked for, 8 bars (worst click; the cell is the worse of
  vocals with formants kept and the other stems without):

| ratio | 0 st | +3 | -3 | +7 | -7 |
|---|---|---|---|---|---|
| 0.71 | 36 | 52 | 29 | 70 | 25 |
| 0.75 | 25 | 59 | 9 | 61 | 26 |
| 0.85 | 19 | 51 | 11 | 46 | 50 |
| 0.95 | 9 | 23 | 22 | 65 | 62 |
| 1.05 | 12 | 31 | 39 | 33 | 94 |
| 1.15 | 27 | 16 | 48 | 25 | 120 |
| 1.25 | 30 | 10 | 66 | 21 | 130 |
| 1.33 | 49 | 15 | 68 | 17 | 147 |
| 1.41 | 49 | 27 | 90 | 22 | 152 |

  Table 5, 16-bar slices to 128 BPM with the shipped stretch (worst click; for the shifted
  columns vocals / the other stems). With a shift a loop goes in one call only up to 1,003,921
  frames, so only the first row does:

| slice -> session bars | ratio | frames | pieces at 0 st / with a shift | 0 st | +3 | -3 | +5 | -5 | +7 | -7 |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 -> 16 | 0.75 | 992,256 | 1 / 1 | 26 | 91 / 91 | 11 / 8 | 51 / 51 | 1 / 0 | 61 / 56 | 23 / 26 |
| 16 -> 16 | 1.05 | 1,389,152 | 1 / 2 | 27 | 31 / 14 | 41 / 42 | 22 / 22 | 52 / 40 | 33 / 26 | 94 / 85 |
| 16 -> 16 | 1.28 | 1,693,440 | 1 / 2 | 36 | 15 / 11 | 62 / 64 | 4 / 3 | 231 / 236 | 19 / 12 | 150 / 129 |
| 16 -> 16 | 1.33 | 1,759,584 | 1 / 2 | 49 | 15 / 13 | 68 / 67 | 3 / 1 | 99 / 93 | 19 / 10 | 148 / 147 |
| 16 -> 32 | 0.75 | 1,984,512 | 1 / 3 | 30 | 70 / 70 | 12 / 13 | 52 / 52 | 1 / 1 | 61 / 53 | 24 / 26 |
| 16 -> 32 | 1.05 | 2,778,320 | 2 / 3 | 23 | 14 / 14 | 44 / 41 | 21 / 21 | 60 / 56 | 38 / 32 | 101 / 88 |

  Table 6, the shifted cells of the five rows that are cut, as they were stretched before the
  limit on shifted calls: in one call, and the last row in the two pieces it takes at 0 semitones:

| slice -> session bars | ratio | +3 | -3 | +5 | -5 | +7 | -7 |
|---|---|---|---|---|---|---|---|
| 16 -> 16 | 1.05 | 31 / 16 | 40 / 61 | 21 / 21 | 44 / 47 | 43 / 37 | 94 / 79 |
| 16 -> 16 | 1.28 | 17 / 11 | 91 / 77 | 6 / 3 | 441 / 426 | 19 / 15 | 413 / 447 |
| 16 -> 16 | 1.33 | 17 / 16 | 74 / 67 | 5 / 1 | 132 / 93 | 21 / 12 | 648 / 641 |
| 16 -> 32 | 0.75 | 156 / 157 | 15 / 8 | 65 / 65 | 1 / 1 | 67 / 60 | 24 / 35 |
| 16 -> 32 | 1.05 | 27 / 16 | 42 / 59 | 21 / 21 | 60 / 55 | 45 / 39 | 96 / 86 |

  So, for 8-bar loops, the shifts measured from -3 to +7 (-3, -2, -1, +1, +2, +3, +5 and +7) stay
  at or under 88 except -3 at ratio 1.41 (90); a downward shift of 5 or more does not (119 at -5,
  263 at -7). On 16-bar slices (table 5) the worst is 91 at +3 (16 -> 16 at ratio 0.75, the row
  that is one call), 68 at -3, 52 at +5, 236 at -5 (16 -> 16 at 1.28, in two pieces), 61 at +7
  and 150 at -7. Where a step was in the call the pieces remove it: 1.28 at -7, which table 3 has
  leaving its line at 1.5 x 2^20, read 413 / 447 in one call and reads 150 / 129. Where none was
  they still help, because the slope error of the probe has less length to grow over: 16 -> 32 at
  0.75 and +3 read 156 / 157 in one call of 1.98 M frames and reads 70 / 70 in three pieces, and
  16 -> 16 at 1.28 and -5 read 441 / 426 and reads 231 / 236 (table 3 has both pairs on their
  line to the end). Beyond 7 semitones only table 4 has figures: 67 at -8, 42 at -9 and 100 to 262
  at -12. The grid test
  keeps one shifted case, +3 semitones at 124 -> 128 (8 bars), at 88; it reads 21. A second test
  holds a 16-bar slice at 100 -> 128 and -7 semitones (the 447 and 129 of the two tables, which
  the test's own click reads the same) at 250.
- **Real stems** (track 5 at 130.01 BPM to 124 and 138, track 2 at 140.01 to 128, all four stems,
  8 bars): the lag against a plain resample of the same slice, which has exact timing and the
  wrong pitch, by envelope cross-correlation in 1.5 s windows. Uncorrected, it grows steadily to 400
  to 450 frames at the end of the loop (drums, vocals and other on track 5). Corrected, it has no
  trend and scatters by about plus or minus 80 frames (vocals, other) or 110 (drums); a few windows
  picked the wrong correlation peak (bass in several, one vocal window at 2943), which is this
  check failing, not the stretch. The check is coarse.
- **Pitch error:** the resample changes the pitch by its own ratio, `1200 x log2(grid)` cents:
  at most 2.63 cents on the nine rows of table 1. The largest slope error in 418 probes was 0.26
  percent, which is 4.5 cents: the largest measured. The code lets a probe through up to 0.4
  percent out (`MAX_RATIO_ERROR`), which is 6.9 cents: the bound. That is a constant offset on the
  whole loop that depends on the ratio. It is **unlistened**, like the rest of the pitch path.
- **Cost** (this Mac, busier than for section 6: uncorrected call A took 1.68 s for four stems here
  against 1.27 s there; 3 to 4 repeats, so compare within the list):
  - The probe alone: 0.46 s median (0.38, 0.47, 0.45, 0.63), once per new (ratio, shift, settings)
    in the process. A pitch-shifted deck needs two (the vocals, and the other three), which run
    at the same time on different threads.
  - The padding and the resample add about 0.1 s to one stem (0.87 s against 0.76 s).
  - Four real stems (track 5 at 130.01 BPM to 124) through `stretch_many` on 4 threads: 2.11 s at a
    new ratio (1.98, 2.18, 2.11), 1.80 s when the ratio is already measured (1.90, 1.55, 1.80),
    1.68 s for call A alone with no correction (1.68, 1.80, 1.57). So **about +0.4 s at a new
    ratio and +0.1 s after**; the 2 s target of section 7 is not met on a busy machine when the
    ratio is new, where it was marginal before.
  - A tempo change re-stretches every loaded loop and each track's ratio is new, so each deck
    adds one probe (two with a shift); probes for different ratios do not wait for each other.
    Eight decks would add about 3.7 s of work, spread over the 4 threads (extrapolated, not
    measured).
  - A long loop is stretched piece after piece in one call, and the four stems of a deck still run
    side by side. A 16-bar slice on 32 session bars (2.65 M frames) took 1.9 s in the grid test,
    probe included. With a pitch shift a 16-bar slice of a track under about 169 BPM is now two or
    three calls where it was one; the 1.69 M-frame slice at -7 semitones took 1.2 s in its test, in
    two pieces, probe included. The cost of the extra calls was not measured apart from that.
- **Rulings:**
  - Every stretch goes through the corrected path. An unshifted loop within 32 frames of the length
    wanted (a 128 BPM slice is 661,500 frames against 661,504) is cut or padded at the tail and
    written through, with no Rubber Band and no probe.
  - The 88-sample limit stays in `test_clicks_land_on_the_grid` at 4 ratios, both extremes, one
    16-bar loop, one 16-bar loop on 32 bars and one +3 semitone case. Do not loosen it; if a Rubber
    Band or pedalboard upgrade changes the figures, the test will say so.
  - A call to Rubber Band never has more than 2^21 - 8192 input frames at 0 semitones, and never
    more than 2^20 - 8192 with a pitch shift. (The ruling after the second review was 1,444,384
    frames for a shifted call unless the scan found a step below that; it found the one at 2^20,
    table 4.) A loop that does not fit
    goes in the fewest equal pieces that do, joined by a 5 ms sum-to-one fade at the quietest spot
    near each cut. A test with a sustained signal and the real Rubber Band holds the level within
    1.5 dB of the one-piece stretch for 40 ms windows near the join (it reads 0.13 dB; the old 93 ms
    fade read 3.18 dB, the median of 2.6 dB on real stems being the same effect). A test with
    pieces at different steady levels fails for a join with no fade at all, which the other join
    tests pass. A test with a 16-bar slice at 100 -> 128 and -7 semitones (1.69 M frames) and the
    real Rubber Band holds the worst click at 250: it reads 129 in the two pieces the loop is cut
    into and 447 in one call.
  - Not tried: a swap to R2 (still 175 to 232 frames out at 110 -> 128 and 100 -> 128 in the first
    probe), a fractional-semitone request to cancel the pitch error, a warp that follows the bend
    instead of cutting the loop in pieces, aligning the two pieces in time at a join.

## 10. Formant preservation: it costs a lone tone up to 30 dB, a real stem under 2 dB

Call A as written in section 6 has `preserve_formants=True`. The review found that a steady 1 kHz
tone shifted +3 semitones comes out 10.7 dB down, and ruled that the vocals keep call A while the
drums, bass, other and mix stems use call A with `preserve_formants=False`. At 0 semitones the
option changes nothing (identical in 8 of 8 in section 6, and in 7 of 7 for the timing here), so
unshifted loops are unaffected.

- **A lone tone, reproduced** (2 s of sine, +3 semitones, RMS of the middle second against the
  input, dB):

| tone | formants on | off |
|---|---|---|
| 110 Hz | -1.77 | 0.00 |
| 220 Hz | -0.79 | 0.00 |
| 440 Hz | -3.37 | 0.00 |
| 1000 Hz | -10.68 | -0.01 |
| 2000 Hz | -30.23 | 0.00 |

- **Real stems** (the 8-bar slices in `data/stems/` of track 5, Work REMIX, phrase 11, and track 2,
  16BIT - Skullcrack, phrase 13, read only; shifted by +3 and -3 at the same length; RMS change in
  dB against the unshifted slice; the mix is the four stems added):

| track | stem | +3 on | +3 off | -3 on | -3 off |
|---|---|---|---|---|---|
| 5 | vocals | -0.88 | -0.39 | -0.05 | -0.53 |
| 5 | drums | -1.13 | -0.63 | -0.38 | -0.98 |
| 5 | bass | -0.43 | -0.02 | +0.25 | -0.03 |
| 5 | other | +1.65 | -0.13 | +1.92 | -0.23 |
| 5 | mix | -0.52 | -0.23 | +0.02 | -0.33 |
| 2 | vocals | -0.54 | -0.64 | +0.40 | -1.02 |
| 2 | drums | -0.85 | -0.43 | -0.17 | -0.58 |
| 2 | bass | -0.45 | -0.01 | +0.27 | -0.03 |
| 2 | other | -0.79 | -0.36 | +0.24 | -0.60 |
| 2 | mix | -0.41 | -0.12 | +0.13 | -0.18 |

- **What the numbers say, plainly.** The loss is real for a lone partial and large above 400 Hz,
  but on real stems the setting moves the level by under 2 dB either way (formants on: -1.13 to
  +1.92 dB; off: -1.02 to -0.01), so the numbers support the direction of the ruling for some
  stems and not its size. For bass they nearly contradict it: with formants on it loses 0.43 to
  0.45 dB at +3 and gains up to 0.27 at -3, so there is almost nothing to save in level. They
  support it for "other" on track 5, which gains 1.65 to 1.92 dB with formants on and none with
  them off, and for the mix at +3 (-0.52 and -0.41 on, -0.23 and -0.12 off). For drums neither
  setting is consistently closer (track 5 at +3: -1.13 on, -0.63 off; at -3: -0.38 on, -0.98 off).
  For the vocals off is no closer in level than on (-0.39 and -0.53 against -0.88 and -0.05 on
  track 5; -0.64 and -1.02 against -0.54 and +0.40 on track 2), which fits keeping them on: what
  formant preservation protects in a voice is timbre, and RMS does not measure that. The ruling is
  implemented as given.
- **Not measured:** timbre. Whether a voice sounds better with formants kept and the other stems
  better without is **unlistened**. Six files to listen to are in `data/spike/listen-pitch2/`
  (git-ignored): the bass of track 5, phrase 13, at +3 and -3 with formants on and off, and the
  four-stem mix at +3 with the ruled settings next to the same mix with formants on for every
  stem, one gain shared by each pair.
- **Timing:** the setting changes Rubber Band's timing a little when there is a shift (section 9),
  so the correction for the vocals is measured apart from that of the other three stems.
