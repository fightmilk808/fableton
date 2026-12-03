# mixlab – headless DJ-mix analysis / slicing / warping (no DAW)

Stack: ffmpeg (decode/encode), beat_this (neural beat + true downbeat tracker, CPU), librosa (fallback tracker, segmentation), soundfile, rubberband CLI (time-stretch / pitch-shift).
Everything is free and runs headless.

## Setup (already done on the box)
    python3 -m venv venv && venv/bin/pip install librosa soundfile numpy scipy pyrubberband beat_this
    # beat_this pulls torch (~5 GB venv incl. CUDA wheels; runs on CPU). Checkpoint auto-downloads to ~/.cache/torch/hub on first use.
    # madmom was not used (no wheels for Python 3.13, stale sdist); beat_this installed and ran first try.
    sudo apt-get install -y rubberband-cli ffmpeg

## Usage (run from /workspace/mixlab)
    venv/bin/python mixlab.py analyze  "<mix.mp3>" [--bpm-hint 140 [--octave fold]] [--tracker auto|beat_this|librosa]
    venv/bin/python mixlab.py slice    "<mix.mp3>" --bars 8 [--format wav|mp3] [--bpm-hint X --octave fold]
    venv/bin/python mixlab.py warp     "<clip>" --bpm 128 [--semitones 2] [--src-bpm X]
    venv/bin/python mixlab.py pack     "<mix.mp3>" --bpm 140 --bars 8 [--semitones N] [--format mp3|wav] [--bpm-hint X --octave fold]
                                       # -> out/<mix>/pack_140bpm_8bars/*.mp3 + manifest.json
    venv/bin/python mixlab.py eval     out/<mix>/pack_140bpm_8bars [-n 20]   # QA metrics -> eval.json

`analysis.json` holds: tracker used, raw tracker BPM, global/median BPM, per-beat times, true downbeats, local BPM per beat,
octave-fold stats (which time ranges were corrected), tempo curve per 60 s, segment boundaries (candidate track changes).
`pack` manifest lists per clip: name, src_start/src_end, original_bpm (= bars*4*60 / clip length), target_bpm, time_ratio,
heavy_stretch (|ratio-1| > 25%), out_duration_s. Source files are only read, never modified.
Timing (8 cores, CPU): beat_this ~0.35x real-time-per-minute (27 min mix ~ 60-90 s incl. segmentation); pack ~3-4 min per mix.

## Tempo hints / octave fold
- `--bpm-hint X` : expected tempo. Alone it only seeds the librosa fallback and is recorded in analysis.json.
- `--octave fold`: with a hint, pin the grid to 0.75x-1.5x of the hint. Beats whose smoothed (8-beat median) local BPM is
  below 0.75x hint get midpoints inserted (half-time -> real time); above 1.5x get every other beat dropped. Downbeats in
  corrected runs are re-derived as every 4th beat, phase-locked to the tracker's own downbeats. Runs < 8 beats are merged.
- `overrides.json` (this folder): `{"<mix file name or stem>": {"bpm_hint": 140, "octave": "fold"}}`; CLI flags win.
  Changing hint/octave invalidates the cached analysis automatically.

## How it works
- Beats + downbeats: beat_this over the whole file (tempo may change through the mix). Falls back to the old chunked librosa
  tracker + bass-energy downbeat heuristic if beat_this is not importable (`--tracker librosa` forces it).
- Clips: N bars between true downbeats; a clip is skipped (counted in manifest `irregular_clips_skipped`) if any bar length
  deviates >12% from the clip median. original_bpm comes from the clip's own length, so every packed clip is exactly N bars
  at the target tempo (no octave folding at pack time).
- Segments: MFCC+chroma self-similarity, checkerboard novelty, peaks >= 20 s apart, snapped to nearest downbeat.

## Limitations
- The hint is global: a mix that really spans 70-210 BPM (these two do) gets a per-section fold into 105-210, so many clips are
  stretched a lot. `heavy_stretch` marks > 25%; stretches beyond that sound processed. Hint a different value for a different octave.
- Downbeat phase is neural-net based, not perfect: after a fold the phase of inserted/decimated runs is inferred. `eval` bass-phase
  share is a weak check (syncopated/half-time kicks land on beat 3 legitimately).
- `eval` octave check is a librosa re-estimate on warped clips with a weak prior at the target BPM; it is lenient, treat as a smoke test.
- Segment boundaries are candidates, not identified tracks. Source is 128 kbps MP3 (lossy-from-lossy).
- Irregular stretches (tempo ramps, beatless intros/breaks, scratches) are skipped: ~21-27% of 8-bar windows in these mixes.

## Optional (not installed)
- Demucs stem split: `pip install demucs` (pulls torch, ~2 GB+ and slow on CPU) then `demucs -n htdemucs --two-stems=vocals clip.wav`.
