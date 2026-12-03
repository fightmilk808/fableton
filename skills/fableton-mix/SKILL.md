---
name: fableton-mix
description: >
  Build a DJ mix or a remix from a Fableton library: pick tracks by tempo and key, write a cue
  sheet, check it, bounce or play it through Ableton Live, master it, and make its video (a
  clip edit, a cover video, a beat-synced head-bob, a multicam cut, a layered edit, or a
  psychedelic stem-reactive GLSL "trip" video, each with a tracklist panel). Use whenever the
  user asks for a mix, a set, a 20-minute mix, "make me a mix", a remix, a reflip, a daily
  remix, a VJ loop for a track, a video for a mix, or wants tracks from their library mixed
  together. Not for analysing someone else's recording, and not for single-track key or BPM.
---

# Fableton mix

A mix is a cue sheet (`sets/<mix-id>.py`) that Fableton plays through Live or bounces offline,
plus one visual per track. The tracklist comes from the library, so the pick is repeatable; the
cue sheet is the creative part and is written by hand.

Repo: `$FABLETON_REPO` (default: the checkout this skill sits in). Scripts: `scripts/` beside
this file; `scripts/fabpaths.py` lists every path and environment variable they use. Data
(gitignored): `data/mixes/<mix-id>/`, `data/mixes/ledger.json`, `data/vj/<mix-id>/`,
`data/vj/ledger.json`.

Python dependencies beyond the backend's: `mutagen`, `pillow`, `scipy`, `librosa`, `soundfile`, and `moderngl` for the trip video
(`uv run --with ...` works). Video scripts need `ffmpeg`; they encode with `h264_videotoolbox` on
macOS.

## Before you start

1. **The pool is what has stems.** Only tracks with `stems_state='ready'` and
   `analysis_state='ready'` are eligible. Count them with
   `sqlite3 data/fableton.db "select count(*) from tracks where stems_state='ready'"` and say so
   before promising a mix. Separating more tracks (Separate in the app) grows the pool.
2. **Live must be open** with the Fableton set for playback (`FABLETON_BACKEND=live`). A bounce
   needs no Live.

## Workflow

1. **Pick.** `python3 scripts/pick_tracks.py --mix-id <YYYY-MM-DD> --out data/mixes/<id>/tracklist.json`.
   It skips tracks in the last six recorded mixes and chains by tempo and Camelot key. It fails
   with a count if the pool is too small; report that rather than padding. `reuse_check.py`
   also reads finished mixes' tracklists, for records used as hooks rather than beds.
2. **Visuals.** `scripts/daily.sh <mix-id>` renders quick fallback loops
   (`data/vj/<mix-id>/NNN.mp4`, 32 beats at the track's tempo) so there is always something
   per track. For the real thing, see "Mix video" below.
3. **Write the cue sheet.** Read `references/fine_tuning.md` first: it is what listening taught
   (pairings, levels, joins, the engine's traps). Then follow `references/cue_sheet.md`. Use
   `data/mixes/<id>/tracklist.json` for track ids and BPMs, and `fableton set map` for phrase
   energy.
4. **Check, then play or bounce.** `fableton set check sets/<id>.py`, then `fableton set precut`,
   then `fableton set play` (audible, in Live: only when the user asked for it) or
   `fableton set bounce` (offline, silent).
5. **Master.** `python3 scripts/master.py <bounce dir> <out dir> "<title>"`: -12.2 LUFS through
   a limiter, a 320k mp3 and a 192k phone copy.
6. **Record.** `python3 scripts/record_mix.py data/mixes/<id>/tracklist.json --cue sets/<id>.py`
   once the mix was actually played or bounced. An unrecorded tracklist uses up nothing.

## Visual rules

- **New track, new look.** Two tracks never share a world at the same settings. If material has
  to repeat, it must come back virtually unrecognizable: change the clip position and speed, the
  tint, the crop, the feedback values and the mode.
- **Footage is used once per mix.** A clip under two tracks is a reuse.
- **Fallback loops.** `scripts/vj_loops.py` generates a seamless parameter-based loop per track
  and rejects any whose signature is near an earlier one in `data/vj/ledger.json`.

## Mix video

All video scripts read the tracklist from the mp3's synced lyrics (USLT, one line per entry:
`[02:53.00]Artist - Title  (what plays)`), write to `$FABLETON_MOVIES` and keep their build in
`$FABLETON_WORK/<kind>/<slug>/`. `MIX_ARTIST` sets the artist tag and the panel's brand. Every
one takes `--test START DUR` (render a slice into the build folder): look at its frames before a
full render, and run full renders in the background.

**Clip edit**: `scripts/mix_video.py` puts one looping clip per track (forward then reverse) under
the mix, 1 s crossfades at each track's start, and a tracklist panel where the playing track is
big and bold. It takes the mix audio, a `tracklist.txt` (mix name on the first line, then
`03:38  Artist - Title  (109.8 BPM native, 4B)`), a folder of clips and a JSON map from track
number to clip (keys in the script's docstring).

```bash
python scripts/mix_video.py --audio MIX.mp3 --tracklist tracklist.txt --clips CLIPS/ --map clips.json --out "Mix.mp4" --dry-run
```

- A clip that names a track (a title card) always plays under that track: mark it
  `"title_card": true`. Look at a frame of every clip before mapping.
- A clip that comes back gets a flip, a hue shift and a zoom; give them in the map, or the script
  picks a look and prints it.
- Clips with black bars sit over a blurred fill of themselves; `"fit": "full"` turns that off.
- Text is drawn with Pillow, so an ffmpeg without drawtext works. `--video-bitrate 1M` for mostly
  still pictures.

**Cover video**: `python scripts/mix_video_auto.py MIX.mp3 [MIX2.mp3 ...]` uses the mix's
embedded cover as the picture, a slow zoom per entry, at 1 Mb/s. About 2x realtime.

**Head-bob video**: `python scripts/mix_video_headbob.py MIX.mp3 --image STILL.png --head cx,cy,rx,ry`:
a still of a seated person (cropped to 1280x720) nods on every beat of the mix under the panel, and
prints YouTube timestamps. `--head` is the head's ellipse in the 1280x720 frame (centre and radii in
pixels); `HEADBOB_IMAGE` and `HEADBOB_HEAD` set them once. No still ships with the repo.

- Beats come from librosa on the mix, smoothed over +-4 beats; nod size follows loudness. If
  the nods sit between the hits, `--phase 0.5`.
- `--loop BPM [--beats 16]`: a silent seamless loop for playlist videos.
- Measure the head ellipse on your still before a full render, then check a `--test` slice: a
  wrong ellipse warps the background instead of the head.
- No chapters in the mp4: some ffmpeg builds write mp4 chapter times wrong past about 1:46.
  YouTube reads the timestamps from the description instead.

**Multicam video**: `python scripts/mix_video_multicam.py MIX.mp3 --shots DIR --families "side:a.mp4,b.mp4;front:c.mp4"`
cuts between shots on the mix's bar lines: holds of 1 to 4 bars by loudness, a cut on every
track change, shots forward only, two shots of one angle never back to back.

**Layered video**: a second pass over a no-panel multicam base:
`python scripts/mix_video_layered.py MIX.mp3 --base BASE.mp4 --texture smoke.mp4 --cutout person.png --stamp logo.png`.
A texture screened in by loudness, a punch-in on every beat, a flash and stamp on each track
change, RGB split on the loudest bars, the cut-out as a double exposure on drops, a vignette,
then the panel.

**Trip video**: `python scripts/mix_video_trip.py MIX.mp3 --show references/trip/shows/<name>.json`.
A GLSL world per record, all driven by the mix's own stems (htdemucs from the backend venv):
kick, snare and hat hits, bass and other levels, vocal onsets and a 64-band spectrum drive the
world and the post pass (punch-in, chromatic split, bloom, feedback trails, a flash per record).

- Worlds are `references/trip/worlds/*.glsl` (14, each with modes 0 and 1): mycelium, mandala,
  geometry, voronoi, tunnel, julia, gyroid, kifs, oilfilm, spiral (give it feedback 0), hyper,
  contour, blobs, smoke. Palettes are four hex colours (`PALETTES` in the script, or inline).
- The show file picks world, mode, palette and trail strength per record; `shows/example-*.json`
  are worked examples. Without `--show`, one is dealt out into the build folder for editing. The
  script refuses a world used twice at the same mode and palette.
- The panel shows only the playing entry and the ones before it; `--show-upcoming` lists all.
- `--stills T,T,...` writes a contact sheet first: a raymarched world can come out black or
  flat, and a palette can wash out. A full render runs about 2x the mix's length.
- Raymarch traps: shade only real hits (a ray that runs out of steps is not a surface), never
  take a zero-size normal step (NaN = black), start the camera in open space, and threshold
  bloom so feedback can't build up to grey.

**Live trip VJ page**: `references/trip/live/build_vj.py` assembles `template.html` with the same
worlds into one `index.html` that plays an mp3 in the browser and reacts in real time (WebGL2
off a Web Audio analyser of the full mix, so hits are blunter than the offline video). Show
files are used when the mp3's name matches.

**Cover frame**: `python scripts/cover_frame.py ART.png OUT.png --series daily --no 19 --style "Style" --date 2026-11-09 --secs 743`
puts one fixed text layout over any square art, so a series of covers sorts cleanly. Fonts are in
`references/fonts/` (SIL Open Font License).

## Offline engine (no Live)

For a mix rendered entirely offline, use the engine in `engine/` (its README has the whole method): write a plan
`mix.py` (beds with zone tempos, a cue of seamless joins, hooks from vocal stems, phrase chops, 16-step patterns,
holds and fills), then `fableton-engine prep`, `render -r N`, `measure -r N`, `groove -r N`, and `finish -r N --out
X.mp3`. Render rounds until `measure` is clean, then say "measured, not heard" until someone has listened.

## Remix

One record reflipped: its vocal over other records' drums and bass, its own beat at the open and
the close, 4 to 6 minutes in one tempo zone. Shape, rules and tools: `references/remix.md`.

1. `scripts/daily_remix.sh <id>`: `pick_remix.py` writes `data/mixes/<id>/remix.json` (lead,
   beds, levels, drum offsets) and `vj_loops.py` renders a fallback loop per track.
2. Maps and levels: `fableton set map data/mixes/<id>/track-maps.json <ids>`,
   `levels.py data/mixes/<id>/levels.json <ids>`, `phrase_offsets.py <ids>`, `tuned_chroma.py` on
   the phrases you mean to pair.
3. Write the cue sheet, `fableton set check`, `estimate.py`.
4. Bounce: `fableton set precut <sheet> --force <ids>`, `fableton set bounce <sheet> <dir>`,
   `cells.py <dir>`, then `master.py <dir> data/mixes/<id> "<title>"`.
5. Record: `record_mix.py data/mixes/<id>/remix.json --cue sets/<id>.py --minutes <minutes>`. The
   ledger keeps the lead, and `pick_remix.py` never picks that song as a lead again.

A scheduled agent can run these steps daily (bounce, master, record, report) without ever
playing through Live.

## Limits, stated plainly

- Shader videos are rendered offline from a finished mix, not live in Live. Fallback loops are
  plain files; AbletonMCP has no video-clip tool, so they are loaded by hand.
- A new GLSL world needs a look at stills before it counts as done.
- Track selection uses tempo and Camelot key only. It does not judge taste.
- The cue sheet is written by an agent, so the first cut of any mix needs listening before it
  counts as good.
