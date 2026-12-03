<p align="center">
  <img src="docs/images/logo.png" width="140" alt="Fableton">
</p>

<h1 align="center">Fableton</h1>

<p align="center">
  Eight decks, four real stems each, launched from a browser grid and played by Fableton itself. Ableton Live is optional.<br>
  Pick a track; it comes back split into Vocals, Drums, Bass and Other, warped and looped on a phrase, ready to launch.
</p>

<p align="center">
  <img alt="macOS Apple Silicon" src="https://img.shields.io/badge/macOS-Apple%20Silicon-111?logo=apple&logoColor=white">
  <img alt="Ableton Live optional, 12.4+" src="https://img.shields.io/badge/Ableton%20Live-optional-f5a623">
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776ab?logo=python&logoColor=white">
  <img alt="React 19" src="https://img.shields.io/badge/React-19-20232a?logo=react&logoColor=61dafb">
  <img alt="Demucs htdemucs_ft" src="https://img.shields.io/badge/stems-Demucs%20htdemucs__ft-7b61ff">
  <img alt="tests" src="https://img.shields.io/badge/tests-656%20passing-2ea043">
</p>

<p align="center">
  <img src="docs/images/fableton-desktop.jpg" width="880" alt="Fableton on the Mac: library on the left, the 8 by 8 clip grid and deck strips in the middle, track detail on the right">
</p>

<p align="center">
  <img src="docs/images/fableton-grid.gif" width="720" alt="Picking a track, launching clips, pulling drums and bass out of a deck, and launching a whole scene">
</p>

<p align="center">
  <img src="docs/images/ipad-landscape.png" width="560" alt="Fableton on an iPad held sideways: the full layout">
  &nbsp;&nbsp;
  <img src="docs/images/ipad-portrait.png" width="270" alt="Fableton on an iPad held upright: the performance layout with the grid, stem toggles, faders and transport">
</p>

<p align="center"><sub>Every picture here is the built-in demo: invented tracks and a stand-in for Ableton Live, with no sound. <a href="#try-it-without-ableton">Run it yourself.</a></sub></p>

## What it does

| | |
|---|---|
| **Library** | Watched folders, Spotify and YouTube links, or the open Live set (Live mode). Every track is analyzed in the background: tempo, downbeats, key, phrases, waveform. |
| **Stems** | Demucs `htdemucs_ft` on the Apple GPU splits each track into four stems, 30 to 60 s per track on an M4. |
| **Decks** | An 8 by 8 grid. Tap a cell and a deck gets four loops, one per stem, each an exact 8-bar slice stretched to the session tempo. Stems toggle, decks fade, keys shift by semitone. |
| **Fableton plays the audio** | A built-in audio engine does the playback, tempo stretching, key shifts, mixing, crossfading and recording (to FLAC), through the Mac's sound card. Ableton Live is optional: with `FABLETON_BACKEND=live` Live does the audio instead, driven over the AbletonMCP remote script and mirrored back within half a second. [See Live mode.](#live-mode) |
| **iPad** | The same app installs as a web app on an iPad over Wi-Fi or Tailscale and shows a performance-only layout. |
| **Scripted sets** | A cue sheet in Python plays a whole set through the API on Live's bar grid (Live mode), records it, and the analysis tools measure the result. [See below.](#scripted-sets) |

Design: [docs/design.md](docs/design.md).
Measurements behind the design choices: [docs/measurements.md](docs/measurements.md).

## How it fits together

```
 Browser (Mac, iPad) ──HTTP + websocket──▶ FastAPI backend ──pipe──▶ audio engine ──▶ sound card
        │                                     │  SQLite library, job worker          (stretch, mix, record)
        │                                     │  Demucs (MPS), beat_this, ffmpeg
        └────────── engine state ◀────────────┘  spotdl / yt-dlp
                                              │
                                              └─ or, with FABLETON_BACKEND=live ──TCP 9877──▶ Ableton Live
                                                                              32 stem tracks + Resample
```

## From a Spotify link to stems on a deck

```mermaid
flowchart LR
    A["Spotify link<br/>pasted in the Library"] --> B["spotdl<br/>downloads the audio"]
    Y["YouTube or other link"] --> Z["yt-dlp"]
    B --> C["data/downloads/"]
    Z --> C
    C --> D["Library<br/>hashed, added to SQLite"]
    D --> E["Analysis<br/>tempo, downbeats, key,<br/>8-bar phrases, waveform"]
    E --> F{"Tap a grid cell"}
    F -->|stems ready| H["Slice<br/>one exact 8-bar WAV<br/>per stem"]
    F -->|no stems yet| G["Full mix plays<br/>on the Vocals track"]
    G --> S["Demucs htdemucs_ft<br/>vocals, drums, bass, other"]
    S --> H
    H --> I["Deck: 4 loops, stretched to the session tempo"]
    I --> J["Grid shows the engine's state"]
```

A pasted link becomes a download job. The new file is analyzed in the background. The first
time you put it on a deck it plays as a full mix while Demucs separates it, then the deck
reloads with all four stems on the same phrase and pitch.

## Try it without Ableton

The demo runs the whole app in [Live mode](#live-mode) against invented tracks and a small
stand-in for Ableton Live: a socket server that answers the commands Live's remote script
answers. No Ableton, no Demucs, no music files, and the audio engine is not started.

```bash
cd frontend && npm ci && npm run build && cd ..
cd backend && uv sync && uv run python ../scripts/demo.py
```

Open the link it prints. Every control works, but the demo shows the screens without sound;
the real app no longer needs Ableton either. It keeps its own data in `demo-data/` and its
own port (8770). `uv run scripts/screenshots.py` retakes the pictures
in this README from it.

## Set up with an agent

Paste this into Claude Code, or any coding agent with a shell, from the folder where you
want the project:

```text
Set up Fableton (https://github.com/fightmilk808/fableton) on this Mac.

1. Check the requirements and tell me what is missing before installing anything:
   macOS on Apple Silicon, uv, Node 20+, ffmpeg, spotdl and yt-dlp. Ableton Live 12.4+ with
   the AbletonMCP remote script (it listens on 127.0.0.1:9877) is optional; only step 5 uses it.
2. Clone the repo, then run `uv sync` in backend/ and `npm ci && npm run build` in frontend/.
   Copy .env.example to .env.
3. Prove the install: start `uv run python ../scripts/demo.py` from backend/,
   open the link it prints, and confirm the grid shows eight demo tracks and "Connected".
   Stop the demo afterwards.
4. Run the tests: `uv run pytest -q` in backend/, `npx vitest run && npx tsc -b` in frontend/.
   Report failures with their output; do not skip them.
5. Optional, and only if I want Ableton Live mode: stop and ask me before touching Ableton.
   When I say Live is open on a new, empty set, run `uv run fableton live-setup` from
   backend/ and tell me to save the set as "Fableton". Never run it in a set that already
   has clips. Skip this step otherwise.
6. Start the app with ./dev.sh and give me the link it prints. Treat the token in that link
   as a secret: do not paste it into commits, issues or logs.

Do not install Ableton Live, change system settings, or download music for me. Finish with a
short list: what was installed, what passed, and anything I still need to do by hand.
```

## Requirements

- macOS on Apple Silicon (Demucs runs on the GPU through MPS)
- A sound card for the audio engine (the Mac's own output is fine)
- `uv`, Node 20+, `ffmpeg`
- For link downloads: `spotdl` (Spotify links) and `yt-dlp` (everything else)
- Optional, for scripted sets and Live mode: Ableton Live 12.4 or newer with the [AbletonMCP](https://github.com/ahujasid/ableton-mcp) remote script enabled (it listens on 127.0.0.1:9877)

## Install

```bash
git clone https://github.com/fightmilk808/fableton.git && cd fableton
cd backend && uv sync && cd ..
cd frontend && npm ci && cd ..
cp .env.example .env     # optional settings; the defaults work
```

The first `uv sync` pulls torch. The Demucs model (about 300 MB) downloads on the first
separation and the beat tracker (77 MB) on the first analysis, both cached under `~/.cache/torch`.

## Run

```bash
./dev.sh
```

It prints two links. Open the first on this Mac. The link carries a token; after the first
visit a cookie keeps you signed in and the token disappears from the address.

## Audio

The audio engine plays through the system's default output device. To use another, set
`FABLETON_AUDIO_DEVICE` in `.env` to its name or its number, and list what is available with:

```bash
cd backend && uv run fableton devices
```

It prints one line per output, `<index>  <name>`, with ` (default)` after the one used when
none is chosen.

- **Start-up**: the app answers at once and restores the saved slots in the background,
  stretching any loop that is missing. Tempo, quantize, the crossfader, faders, mutes, solos
  and stem mutes are saved and come back.
- **Timing**: loading a four-stem deck takes about 1 to 2 s, and up to about 4 s on a busy
  machine. A tempo change costs about 1 to 2 s per playing deck and lands on a bar line;
  the decks play on at the old tempo until then. With a key shift a loop can sit a few
  milliseconds off the grid; [docs/measurements.md](docs/measurements.md) (sections 9 and
  10) has the details.
- **Recordings**: the record button writes the master output to `data/recordings/` as FLAC.
- **No engine or sound card**: while the engine process is down (it is restarted by
  itself), every request that needs it (a load, a launch, the mixer, tempo, transport,
  recording) answers with a 409 and the reason. While the engine is up but its audio
  device is not open (still opening, missing or unplugged), launching a cell or a scene
  and Start are refused with the reason, and the other controls work. The library works
  either way, and the connection line shows the reason.

## Live mode

Set `FABLETON_BACKEND=live` in `.env` to have Ableton Live make the sound, as Fableton did
before it had its own engine. Scripted sets, deck buses and "Pull files from the open Live
set" need it.

Each backend keeps its own grid. The engine's grid started as a one-time copy of Live's;
since then a deck loaded or cleared on one does not appear or disappear on the other, so
Live mode shows the decks Live holds clips for, and nothing that was only loaded on the engine.

Then build the template:

1. In Live: File, New Live Set.
2. In a terminal: `cd backend && uv run fableton live-setup`
3. Save the set as `Fableton`. Open it whenever you use Fableton.

The command adds 32 audio tracks named `D1 Vocals` through `D8 Other`, a `Resample` track
with its input set to Resampling, eight scenes and two returns, and puts decks 1 to 4 on
crossfader A and 5 to 8 on B. It refuses to run in a set that already has clips. Fableton
finds the tracks by name, so you can reorder, colour or group them.

Optional, once the template exists: `uv run fableton live-buses` adds a bus track per deck
(`D1 Bus` to `D8 Bus`) with Ableton's Kamoni Live Strip rack on it, routes the deck's four
stem tracks into the bus and moves the crossfader assignment to the buses. Each bus has
input set to No Input and monitoring In. Save the set afterwards.

## iPad

Build the front end once so the backend can serve it (the Vite dev server is for the Mac):

```bash
cd frontend && npm run build
```

Then, on the same Wi-Fi or over Tailscale, open the iPad link `dev.sh` prints (port 8765,
with the token). Add it to the home screen for a full-screen app. An installed web app
has its own cookie jar, so the first launch shows a small page asking for the token: paste
the one from `dev.sh`. In any window under 1024 px wide (an iPad held upright, a phone) the
app shows the performance layout only: grid, stem toggles, faders, crossfader, transport.

## Library

- **Folders**: add a folder in the Library panel. It is scanned now and watched after.
- **Links**: paste a Spotify or YouTube link. The file lands in `data/downloads/`.

- **Live** (Live mode only): "Pull files from the open Live set" imports the audio behind its clips.

Every new track is analyzed in the background (tempo, downbeats, key, phrases, waveform).
Separation runs when you ask for it, or automatically the first time you load a track that
has no stems yet. Until then the full mix plays on the Vocals track; when the stems are
ready the deck is reloaded with all four, keeping its phrase and pitch.

Each deck loop is an exact power-of-two-bar slice of a stem at the track's own tempo, and the
engine stretches it to a whole number of session bars. In Live mode, Live snaps short imports
to a power-of-two beat count, so the slice always lands on the grid (or its half or double
time, which Live picks by whichever is nearer the session tempo).

## Scripted sets

A set is a Python file: appearances of tracks on decks, which phrases they play, which
stems are on, fader moves, pitch shifts, tempo ramps. `fableton set` compiles it, cuts
the slices ahead of time, plays it through the API on Live's 8-bar launch grid, and can
record the result on the Resample track. Scripted sets drive Ableton Live directly, so they need
[Live mode](#live-mode): `set play` refuses to run against an app that is on the engine
(`--dry` still works). [`sets/example.py`](sets/example.py) is a short
one written for the demo library.

```bash
cd backend
uv run fableton set map   ../data/track-maps.json    # which phrases of each track have vocals, drops, breakdowns
uv run fableton set grid  1 2 3                      # how far each track's drums sit from its beat grid
uv run fableton set check ../sets/example.py         # every load, move and launch, window by window
uv run fableton set precut ../sets/example.py        # cut the slices now so loads take 2 s instead of 4
uv run fableton set play  ../sets/example.py --dry   # rehearse against a simulated clock
uv run fableton set play  ../sets/example.py         # play it, for real, through Live
uv run fableton set bounce ../sets/example.py out/   # offline rebuild with separate vocal and bed buses, for analysis
```

A plan in brief:

```python
TEMPO0 = 92
BPM = {4: 92.0, 3: 110.0}                   # track id -> tempo, from the library
RECORD = True                               # capture Live's output on the Resample track
APPEARANCES = [
    # deck 1 plays the opener's phrases 0, 2, 3, 4 (8 bars each), then phrase 5 as a 16-bar section
    dict(name="Opener", deck=0, track=4, start=0, phrases=[0, 2, 3, 4, (5, 16)], vol=0.80, thin=True),
    # the next track's vocal rides the last two windows, 2 dB up
    dict(name="Next vocal", deck=4, track=3, start=4, phrases=[0, 4], stems="V---", vol=0.88),
]
EVENTS = [(6, 4, "tempo", 96), (6, 12, "tempo", 100)]   # window, beat, kind, value
```

`stems` names what is on (`V D B O`, `-` for off); `events` change stems or volume at a
beat inside a window; `thin` pulls bass then drums for the last two bars before a cut;
`pitch` shifts the deck in semitones; an entry `(index, 16)` plays a 16-bar section straight
through (longer sections are consecutive 16-bar entries: Live imports files past about a
minute as unwarped long samples). Live's fader is about 37 dB per unit near the top (0.85 is 0 dB).

A loop that works for tuning a set: play with `RECORD = True`, hand the recording and
the plan to an analysis pass (loudness and true peak per window, vocal-over-bed level,
low-end holes, key fit of every stacked pair by chroma, vocal-to-bed lag by drum phase),
then fix the plan and play again.

## Keyboard (Mac layout)

| Keys | Action |
|---|---|
| 1 to 8 | Launch or stop that deck in the selected scene |
| Q to I | Toggle Vocals on decks 1 to 8 |
| A to K | Toggle Drums |
| Z to , | Toggle Bass |
| Space | Play or stop |
| Left, Right | Move the focused deck's loop to the previous or next 8-bar phrase. The deck is reloaded: the engine cuts and re-stretches it, about 1 to 2 s, and a playing deck changes on the next bar line; in Live mode the slices are re-imported, about a second |
| Up, Down | Tempo plus or minus 1 |
| Shift plus 1 to 8 | Focus a deck |

In Live mode, APC40 and other controllers are mapped in Live as usual.

## Mixes as a skill

Two agent skills drive the whole pipeline, from library to finished video:

<p align="center">
  <img src="docs/images/trip-video-stills.jpg" width="880" alt="Three frames of a trip video: a red mycelium kaleidoscope, a green mandala and a yellow tunnel, each with the tracklist panel showing the record playing">
</p>
<p align="center"><sub>Stills from a trip video of a four-minute engine-rendered mix: one GLSL world per record, driven by the mix's own stems.</sub></p>

| Skill | What it does |
|---|---|
| [`fableton-mix`](skills/fableton-mix/SKILL.md) | Picks a tracklist by tempo and Camelot key, writes and checks the cue sheet, bounces and masters it (-12.2 LUFS, 320k and phone mp3s), builds one-record remixes, and makes the mix's video: a clip edit, a cover video, a beat-synced head-bob, a multicam cut, a layered edit, or a psychedelic stem-reactive GLSL "trip" video with 14 shader worlds, each under a tracklist panel. [`references/fine_tuning.md`](skills/fableton-mix/references/fine_tuning.md) is what listening to dozens of takes taught: levels, joins, pairings and the engine's traps. |
| [`fableton-stem-mix`](skills/fableton-stem-mix/SKILL.md) | Advanced multi-stem arrangements over the 8 decks: teasing, thin-outs, layering and bus macros. |

```mermaid
flowchart LR
    L["Library<br/>stems + analysis"] --> P["pick_tracks.py<br/>tempo + key chain"]
    P --> C["Cue sheet<br/>sets/&lt;id&gt;.py"]
    C --> K["fableton set check"]
    K --> B["set bounce<br/>(or set play in Live)"]
    B --> M["master.py<br/>mp3s"]
    M --> V["mix_video_*.py<br/>videos"]
    M --> R["record_mix.py<br/>ledger: no repeats"]
```

Copy or symlink a folder into `~/.claude/skills/` to use it in Claude Code. The scripts find the
repo by themselves; `skills/fableton-mix/scripts/fabpaths.py` lists the environment variables
that move their data, build and output folders and set the artist name.

## Offline mixes: the engine

[`engine/`](engine/README.md) renders whole mixes offline from the library's stems, without Ableton: beds on measured
bar grids, seamless drum-under joins with beat-by-beat tempo glides, vocal hooks placed on bar lines, hooks chopped
into swung 16-step parts, holds over native stops, a mastered and measured render, and a tagged mp3 with its
tracklist as synced lyrics. A mix is one plan file; a four-minute round renders in about 20 seconds.

```bash
cd engine && uv sync --extra tag
uv run fableton-engine prep ~/mixes/my-mix && uv run fableton-engine render ~/mixes/my-mix -r 1
```

## Just the stems

[`stemgrab/`](stemgrab/README.md) is a small command-line tool that needs none of the
app: a Spotify link in, four tagged stems per track out, written into any folder (a MEGA
or other synced folder works). It has its own `pyproject.toml`; see its README.

## Where things live

`data/` (ignored by git): `fableton.db`, `token`, `downloads/`, `stems/<hash>/`, `peaks/`, `recordings/`.

## Tests

```bash
cd backend && uv run pytest -q
cd frontend && npx vitest run && npx tsc -b
```

Live and the sound card are faked in tests, and the tests talk only to those fakes, on
this machine.

## No music here

This repo holds code, docs and a demo library of invented tracks, and no audio. Fableton downloads,
separates and plays music you choose; what you may do with a recording, its stems and anything
mixed from them is up to the rights in that recording.

## Licence

Fableton is free software under the GNU General Public License, version 3 or (at your
option) any later version. The full text is in [LICENSE](LICENSE).
