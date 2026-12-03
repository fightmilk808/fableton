# Fableton engine

An offline DJ-mix renderer over a Fableton library. You write a plan (which records, which bars, how they join, which
hooks ride on top); the engine prepares the material from the records' stems, renders the mix, masters it, measures
it and tags the mp3. No Ableton, no realtime: every placement is computed on measured bar grids, so a round can be
changed and rendered again in about 20 seconds for four minutes of mix.

```mermaid
flowchart LR
    L["Fableton library<br/>stems + analysis"] --> S["sources<br/>beds from stems"]
    S --> B["beats<br/>beat_this"]
    B --> G["grid<br/>bar grid + bar maps"]
    G --> P["beds<br/>cut + stretched<br/>to zone tempo"]
    G --> H["hooks + slices<br/>from vocal stems"]
    P --> R["render<br/>joins, glides,<br/>phrases, 16-step parts"]
    H --> R
    R --> M["measure<br/>holes, dips, levels,<br/>groove"]
    M -->|next round| R
    R --> F["finish<br/>mp3 + tracklist + tags"]
```

## Install

```bash
cd engine
uv sync --extra tag            # core + mp3 tagging
uv sync --extra beats --extra words --extra tag   # + beat tracking (torch) and word timestamps
```

Also needed on the PATH: `ffmpeg` and `rubberband` (`brew install ffmpeg rubberband`, or your distro's packages). Beat
tracking and transcription use the GPU when there is one (CUDA, or Apple's MPS); `FABLETON_DEVICE=cpu` forces the CPU.

## A mix, step by step

A mix is a folder with a plan, `mix.py`. Start from [`examples/mix.py`](examples/mix.py), point `REPO` at your
Fableton checkout (or set `FABLETON_REPO`), and fill in the track ids from your library:

```bash
sqlite3 ~/fableton/data/fableton.db "select id, artist, title, bpm, camelot from tracks where stems_state='ready' order by bpm"
```

Then, from `engine/`:

```bash
uv run fableton-engine prep ~/mixes/my-mix            # sources, beats, grids, beds, hooks, slices
uv run fableton-engine map ~/mixes/my-mix mobb        # bar map: where the drops, bass and vocals are
uv run fableton-engine words ~/mixes/my-mix           # word times, to find hooks and verses (extra: words)
uv run fableton-engine show ~/mixes/my-mix mobb       # that record's words as lines, with times
uv run fableton-engine render ~/mixes/my-mix -r 1     # a round: renders/r1.wav + report
uv run fableton-engine measure ~/mixes/my-mix -r 1    # holes, energy dips, vocal levels under the beds
uv run fableton-engine groove ~/mixes/my-mix -r 1     # chopped parts against the beds' drums
uv run fableton-engine finish ~/mixes/my-mix -r 3 --out "My Mix.mp3" --cover cover.jpg
```

Every step writes into the mix folder and skips what already exists (delete a file to redo it), so the loop is: edit
`mix.py`, `render` a new round, `measure`, listen, repeat.

| Step | What it does |
|---|---|
| `sources` | Each record's audio, summed from its stems. `source="instrumental"` is drums + bass + other: a bed with no vocal anywhere in it, so borrowed vocals never fight the record's own. `"full"` is the record as itself. Summing stems keeps every file at lag 0 against them, so drum and vocal stems line up without a fit. |
| `beats` | beat_this beats and downbeats per record. |
| `grid` | A constant-tempo bar grid fitted to the beats (`grid.fit`), with the fit error and downbeat agreement. Without a `nominal` tempo it scans the tracker's tempo, half and double and picks the one that fills its grid and fits tightest. Under about 0.6 agreement or over about 12 ms error the grid is flagged: check it before cutting on it. Then per-bar maps of the full mix, sub, drums and vocal. |
| `map` | A record's bars as `bar:full/sub/drums/vox` dB, plus its drops, bass-on stretches and vocal runs. Where a bed starts, ends and has room for a borrowed vocal. |
| `beds` | Each bed cut to the bars the mix uses (plus margins) and pre-stretched to its zone tempo with rubberband, drum stem too. Bar numbers are kept, so the plan addresses the record's own bars. |
| `hooks` | Each hook cut from its record's vocal stem. A sung or rapped hook gets an anchor on its record's bar line so it lands on the bed's; a spoken one (`None`) is never stretched. |
| `slices` | Each hook cut into its hits (syllables, shouts), for 16-step parts. |
| `render` | The mix, its bed and vocal buses, a report (cue, every event, joins, master, pop and dropout checks) and a segs file with every bed's real start and every part's hits. |
| `holes` | A bed's beat-by-beat level: native stops and thin beats to patch with `HOLDS`. |
| `measure` | Loudness, true peak, silent seconds, energy and low-end dips against the running median, and every borrowed vocal's level under the bed. |
| `groove` | Each part's hits against the nearest drum onset of its bed, and the `BED_LEAD` that puts it in the pocket. |
| `finish` | A 320k mp3 with the tracklist (where each bed actually landed) as synced lyrics and ID3 chapters, the cover and the plan's `TAGS`. |

## The plan

```python
BEDS = {"mobb": dict(track=804, a=9, b=33, bpm=86.0, nominal=87.0, source="instrumental")}
CUE  = [dict(t="mobb", a=9, b=33, intro_fade=True),
        dict(t="twof", a=17, b=41, join=("seamless", None)), ...]
HOOKS = {"mobb_verse": ("mobb", 22.29, 44.80, 22.29, 0.30, "first verse, rides clean")}
CHOPS = [("mobb", 13, 1, "phrase", "mobb_verse", hook(-2.5, src_bpm=87.0))]
PATTERNS = [pattern("mobb", 27, 30, "mobb_click", "o", "p", [0, 1, 2, 3, 4], 12, 0.54, "stutter")]
HOLDS = {"oski": [(24, 4, 22, 4, 1)]}       # bar 24 beat 4 <- bar 22 beat 4, one beat
FILLS = {"mobb": fills_every(9, 33)}
```

- **Beds and zones.** A bed is a record's bars `a` to `b` (exclusive) at its zone tempo `bpm`. Keep a run of beds in
  one tempo zone and climb between zones; the engine glides the tempo across the join.
- **Joins.** `seamless` (the default for everything): the incoming record's own drum stem rises under the outgoing one
  for 8 bars, the outgoing sub thins over its last two bars, and when tempos differ the outgoing record glides beat by
  beat to the new tempo (pitch kept) before the incoming one lands on its drop. Also `blend`, `splice`, `slam`, `wash`
  and `fx_full`/`fx_short`; see [`render.py`](fableton_engine/render.py).
- **Chops.** `(bed, bar, beat, kind, hook, options)`. `phrase` places a hook so its anchor lands on that bar line,
  levelled against the bed's local level (`db`), stretched from the hook's own tempo (`src_bpm`) to the bed's. Also
  `stab`, `throw` (with a dotted-eighth echo and wash) and `mangle` (pitched, crushed, stuttered).
- **Patterns.** A hook's hits played as a 16-step part: one or two motif bars (`x` hit, `X` accent, `g` ghost, `s`
  short, `r` 32nd roll, `v` reversed swell, `-` rest; `plan.MOTIFS` has 23), swung, choked, and mutated only on the
  last beat of every 4-bar phrase (`stutter`, `drop`, `rev`, `push`), so it reads as a part, not a loop.
- **Holds and fills.** `HOLDS` replaces a bed's native stops with the same beats from a full bar of the same record, so
  the energy never drops out. `FILLS` puts a rising grain fill (a 16th repeated four times, +60 cents each) on phrase
  ends. `TAPE` adds a tape stop before a big tempo jump.
- **Settings.** `SETTINGS = {...}` overrides the defaults in [`project.py`](fableton_engine/project.py): bed and master
  loudness, overlap and glide lengths, chop levels.

## What the rules come from

These defaults were tuned over many rounds of mixes, each listened to and measured:

- Beds are levelled to -13 LUFS; the master is driven to -10 LUFS into a -1.3 dB limiter and lands near -11.5
  integrated, at or under -1.2 dBTP.
- Borrowed vocals sit 10-12 dB under the bed (6-12 is the working range); a verse that rides clean sits 2-3 dB under.
- Sweeps on an outgoing bed stop at 60 Hz: thin the sub, keep the kick.
- Nothing is gated or ducked for a vocal. If a hook is buried, it moves or gets presence, the bed stays.
- A clean report and a clean measure say nothing about sound. Say "measured, not heard" until someone has listened.

## Tests

```bash
uv run --extra dev pytest -q
```

The tests build a small library of synthetic records (clicks and tones at known tempos), so grids, joins, tempo
glides, hooks, parts, measuring and tagging are checked against ground truth without any music.
