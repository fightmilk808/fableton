# Fableton design

Status: the design the first version was built from.

## Audio engine (2026-10)

Fableton now plays the audio itself. A built-in engine does the playback, tempo stretching,
key shifts, mixing, crossfading and recording, and it is the default backend. It replaced
Ableton Live as the thing that makes the sound; Live remains as a backend, selected with
`FABLETON_BACKEND=live`, and scripted sets, deck buses and "Pull files from the open Live
set" still need it. The measurements behind the engine's choices (stretch quality and speed,
callback headroom) are in [measurements.md](measurements.md), sections 6 to 8.

Everything below is the record of the Live design the first version was built from. Where it
says that Live does the audio, read it as the Live backend.

## What it is

A local performance and mashup tool for one Mac running Ableton Live 12.4 or newer.
Eight decks, each split into four real stems (Vocals, Drums, Bass, Other), laid out as an
8 by 8 clip grid. Live does every bit of audio: playback, warping, mixing, MIDI, recording.
Fableton owns everything around it: the library, downloads, analysis, stem separation, and
a grid UI on the Mac and on an iPad.

Replaces the Grok Build "Clipbay" prototype, whose stems were a band split, whose warp was a
120 ms granular overlap, whose analyzer read 24 seconds, and whose tracks were 30-second
Spotify previews. Nothing from it is kept except the Camelot table and the idea.

## Who it is for

Someone playing live sets and sketching layered mashups (acapellas over instrumentals). Success: pick two tracks from the library, have all eight stems in Live,
warped, looped on a phrase, and launchable in under a minute, with no fiddling in Live.

## 1. Shape and stack

Two local processes in one repo, started with one command (`./dev.sh`).

### Backend: Python 3.12, FastAPI, uvicorn

- SQLite library database (`data/fableton.db`) via the standard `sqlite3` module with a tiny
  migration runner.
- Background job queue (one worker process, a persistent `jobs` table): download, analyze,
  separate.
- Demucs runner on Apple Silicon GPU (torch MPS), `htdemucs_ft`, 4 stems.
- ffmpeg and ffprobe for decode, tags, and peak files.
- spotdl and yt-dlp for link downloads.
- Live socket client: JSON `{type, params}` over TCP to 127.0.0.1:9877 (the AbletonMCP
  remote script already installed in Live). No MCP server in the loop.
- Serves the built front end and a websocket for state.
- Binds 0.0.0.0 on a fixed port with a shared token (generated on first run, stored in
  `data/token`) required as `?t=` on first load and set as a cookie after. Needed for the
  iPad. Never exposed beyond the LAN or tailnet.

### Front end: React 19, Vite, TypeScript, Tailwind

- Single page. No audio in the browser, ever. Every action is an HTTP call; all state
  arrives over the websocket.
- Zustand store mirroring backend state.
- PWA manifest and service worker (shell only, no offline data) so it installs on iPad.

### Live template

Live's remote script cannot create group tracks, and an `.als` cannot be authored safely
by hand, so no `.als` ships. Instead `fableton live-setup` builds the template in a new,
empty set over the socket (it refuses a set that has any clips). You save the result as
`Fableton`. Layout, by name, not by index:

| Track name | Role |
|---|---|
| `D1 Vocals`, `D1 Drums`, `D1 Bass`, `D1 Other` ... `D8 Other` | 32 audio tracks, one per deck stem |
| `Resample` | Audio track for recording (input: Resampling) |

Decks 1 to 4 are crossfader A, 5 to 8 are B. 8 scenes. Return A delay, Return B reverb.
There are no group tracks, so the deck fader sets the volume of all four stem tracks
together. Grouping them by hand in Live is optional and ignored. Live's track list is
flat and any other tracks may exist, so the backend resolves indices by name on connect
(see Live integration) and never hard-codes them.

### Repo

`~/Documents/GitHub/fableton`. Layout:

```
backend/   fableton/ (package), tests/, pyproject.toml (uv)
frontend/  src/, public/, package.json (npm)
data/      gitignored: fableton.db, token, downloads/, stems/, peaks/
docs/      design.md, measurements.md, smoke-checklist.md, images/
```

## 2. Library and ingest

One `tracks` table. Columns: id, content_hash, path, title, artist, duration_s, bpm,
key_name, camelot, first_downbeat_s, beat_grid (JSON array of beat times or a
start+interval pair when steady), phrase_s (JSON array), peaks_path, stems_dir, stems_state
(none, queued, running, ready, failed), analysis_state (same), source (folder, link,
live), source_ref, error, created_at, updated_at.

### Sources

- **Folders.** `watched_folders` table. Scan on start and on filesystem events
  (watchdog). ffprobe reads tags and duration. Content hash (first 1 MB + size) dedupes
  moves and re-downloads. Supported: mp3, m4a, aac, wav, aiff, flac, ogg.
- **Links.** `POST /ingest/link {url}`. Spotify URLs go to spotdl, everything else to
  yt-dlp (`-x --audio-format m4a`), both into `data/downloads/`, which is a watched folder,
  so the result enters through the scan. A `downloads` job row tracks progress and failure.
- **Live.** `POST /ingest/live` reads the open set's arrangement and session clips over the
  socket, collects their `file_path`s, and imports those files as folder tracks.

### Analysis job (per track, full length)

1. Decode to mono 44.1 kHz float with ffmpeg.
2. Beat tracking and downbeats: `beat_this` (CPJKU) on CPU, `dbn=False`. madmom does not
   run on Python 3.12 (see `docs/measurements.md`).
3. BPM from a least-squares line over the longest run of beats whose intervals are within
   8 percent of the median interval. First downbeat is the first model downbeat whose bar
   RMS reaches half the track's median bar RMS. Half and double candidates kept; the one
   nearest 128 is default, the user can fold.
4. Key: chroma CQT averaged over the track, Krumhansl-Schmuckler correlation, mapped to
   Camelot. Confidence stored.
5. Phrases: every 8 bars from the first downbeat, plus any downbeat where RMS over the next
   bar jumps more than 6 dB versus the previous bar (drops and breakdowns).
6. Peaks: 2048 buckets of max-abs, stored as a binary file for the waveform.

Cached; recomputed only on explicit "Re-analyze".

### Separation job

`demucs -n htdemucs_ft --two-stems` is not used; full 4-stem run. Output
`data/stems/<hash>/{vocals,drums,bass,other}.wav`, 44.1 kHz, 16-bit, same length as the
source. Runs on MPS. Expected 30 to 60 s per track on an M4. A whole folder can be queued.
On failure the row shows the error and offers retry.

## 3. Live integration

### Connection

- The Live client holds one socket, reconnects on failure with backoff, and serializes
  commands. Per-command timeout 10 s (the remote script's own default), `batch` inherits
  the longest member.
- On connect: `get_session_snapshot`. The set is accepted only if it contains tracks named
  `D1 Vocals` through `D8 Other` and `Resample`. The backend builds a name-to-index map and
  uses it for every write. If the names are missing, state is `template_missing` and all
  writes are refused. Fableton never writes to a set that is not the template.

### Loading a deck

`POST /decks/{d}/scenes/{s}/load {track_id, phrase_index?}`:

1. If the slot has clips, delete them (`delete_clip` on all four tracks).
2. Cut the chosen phrase (default: the first 8-bar phrase after the first downbeat) to an
   exact 8-bar WAV per stem at the track's own BPM, cached beside the stems as
   `phrase-<index>-<stem>.wav`. Live snaps short imports to a power-of-two beat count
   nearest the session tempo (see `docs/measurements.md` section 4), so an exact
   8-bar file always lands on the track's grid or its half or double. Then
   `create_audio_clip(track, s, slice_path)` for each ready stem. If stems are not ready,
   load the full mix's slice into the Vocals slot now and enqueue separation; when it
   finishes, replace all four.
3. `set_clip_audio(warping=true, warp_mode=6)` (Complex Pro). The loop brace already spans
   the clip; no `set_clip_loop` is needed. A track with no detected grid imports whole.
5. `set_clip_name` to `<title> · Vocals` etc. Clip colour from the Camelot key.
6. Record the placement in a `slots` table so the grid knows what is where across restarts.

Key shift: `PUT /decks/{d}/pitch {semitones}` sets `pitch_coarse` on all four clips in the
deck's playing or selected scene. Stored per slot.

### Launching and mixing

- Cell tap: `fire_clip` on the four tracks (batch). Cell tap while playing: `stop_clip`.
- Scene button: `fire_scene(s)`.
- Stem toggle: `set_track_mute` on that stem's track.
- Deck fader: `set_track_volume` on the deck's group track. Mute and solo likewise.
- Crossfader: `set_crossfader`. Tempo: `set_tempo`. Transport: `start_playback`,
  `stop_playback`, `stop_all_clips`.
- Record: `trigger_session_record` with the Resample track armed. Stop: again.

Live's own launch quantization applies. Fableton exposes it (`set_clip_trigger_quantization`
globally) but does not reimplement it.

### Mirroring

A poll loop at 2 Hz (each bridge round trip costs a flat 400 ms, see measurements.md), one batch per poll: `get_session_snapshot` (tempo, play state, track mute, solo, volume),
clip playing state per slot from `get_track_info`'s `playing_slot_index` and
`fired_slot_index`, `get_track_meters` for the first stem track of each deck, and
`current_song_time` for the beat pulse, which the front end extrapolates between polls.
Diffed and pushed over the websocket as `{type: "live", ...}`. Anything launched from the
APC40 or from Live itself shows within about 600 ms.

## 4. Front end

One screen at desktop width, three regions.

- **Library (left, 280 px).** Search, source tabs (All, Folders, Downloads),
  link paste field, Camelot wheel filter (highlights the focused deck's compatible keys).
  Rows: title, artist, BPM, Camelot swatch, stem state dot. Click picks; a picked track
  is placed by tapping a grid cell.
- **Grid (centre).** 8 columns by 8 rows. Cell shows title and key colour; playing cells
  pulse on the beat. Under each column: four stem toggles, key-shift readout with plus and
  minus, fader, M, S. Bottom bar: transport, tempo, quantize, record, crossfader,
  connection state.
- **Detail (right, 320 px).** Picked or playing track: waveform with downbeats and phrase
  markers, drag or tap to choose the loop phrase, harmonic matches from the library (same,
  plus one, minus one, relative), Analyze and Separate buttons when needed.

Keyboard: 1 to 8 toggle decks in the selected scene; Q to I Vocals, A to K Drums, Z to
comma Bass; Space transport; Left and Right move the focused deck's loop to the previous or next 8-bar phrase (a
re-import of the slices); Up and Down tempo by 1. Shift plus a deck key focuses it. All remappable later.

Connection line always visible: Live connected, template matched, jobs running, with a
one-line reason when something is off.

## 5. iPad companion

Same app, same backend, opened over Wi-Fi or Tailscale at the Mac's address with the token,
added to the home screen as a PWA. Under 1024 px wide the layout becomes performance only:
the grid, stem toggles, faders, crossfader, transport, tempo. No library or detail. Cells
at least 56 px, tall faders, no hover states, pointer events so two fingers on two faders
work. Same websocket, so both screens agree with Live within a poll.

## 6. Failure handling

- Live down or template missing: grid greys out with the reason; library and jobs keep
  working; writes return 409.
- Job failure: error on the row, Retry button, nothing else blocked.
- Socket timeout: one retry, then disconnected state and background reconnect.
- Downloads: spotdl wrong match is a known failure mode; the row shows the matched
  YouTube title so it can be rejected and re-searched.
- Token missing: 401 with a page telling you to open the app from the Mac once.

## 7. Testing

- Live client against a fake socket server replaying recorded JSON responses, including
  timeout and malformed-reply cases.
- Analysis and phrase logic against three short reference files generated in the tests
  (a steady 128 BPM loop, a 124 BPM track with an intro, a 140 BPM half-time track) with
  known BPM, downbeat, and key.
- API with FastAPI's test client and a temp SQLite db.
- Grid and store logic in Vitest. No browser E2E in v1.
- Demucs is not under test; only its job wrapper (command built, outputs found, failure
  surfaced).

## Out of scope for v1

Browser audio of any kind. Custom MIDI mapping (Live's). Arrangement export (it's already
in Live). Multi-user. Anything off this Mac except the iPad view.

## Open items resolved during the plan

- Beat tracker: `beat_this`. Resolved, see `docs/measurements.md`.
- Mirroring: `get_track_info.playing_slot_index`, one batch per poll at 2 Hz. Resolved.
- Import formats: wav, m4a, mp3 all import. Warp on import: Live snaps to a power-of-two
  beat count, so decks load exact 8-bar slices. Resolved, see `docs/measurements.md`.
