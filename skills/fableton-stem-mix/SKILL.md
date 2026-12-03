---
name: fableton-stem-mix
description: "Create professional stem mixes in Fableton: query the library, select compatible tracks, design advanced multi-stem arrangements with teasing, breakdowns, layering and transitions, write checked cue sheets, and play or bounce them through Ableton Live. Use when the user asks to stem mix, make a mix, build a set, arrange stems, layer vocals over beds, or create a DJ-style stem performance with Fableton."
type: workflow
lifecycle: active
---

# Fableton Stem Mix — Extreme Stem Mixing

Build high-quality stem mixes that treat every track as four independent loops (Vocals, Drums, Bass, Other). Design arrangements that use the 8 decks for complex layering, controlled stem muting, teasing, thin-outs, and bus macros. Always work inside the Fableton repository.

## Prerequisites

- Working directory is the fableton repo root.
- Library has tracks with `stems_state='ready'` and `analysis_state='ready'`.
- For playback: Ableton Live open on the Fableton set, `FABLETON_BACKEND=live` in `.env`.
- Commands run from `backend/` with `uv run fableton ...` or from root via the package.

## Workflow

1. **Survey the library**  
   ```bash
   sqlite3 data/fableton.db "SELECT id, title, artist, bpm, camelot, duration_s FROM tracks WHERE stems_state='ready' AND analysis_state='ready' AND missing=0 ORDER BY bpm;"
   ```
   Count ready tracks. If fewer than ~8 for a long mix, note it and suggest separating more.  
   If chord/melody columns exist, also pull those for the candidate tracks.

2. **Pick or accept a tracklist**  
   Prefer the existing `skills/fableton-mix/scripts/pick_tracks.py` for tempo/Camelot chaining, or select manually for a specific vibe. Prefer neighbours on the Camelot wheel (same, ±1, or relative). Fold BPMs to the session range when needed.  
   When chord progressions are available, further prefer tracks whose main phrases share or complement progressions.

3. **Map phrases**  
   ```bash
   cd backend && uv run fableton set map data/track-maps.json
   ```
   Read the maps: which phrases contain vocals, drops, breakdowns, or silence. Never launch a phrase that starts with empty bars.  
   Cross-reference with chord/melody data if present to confirm harmonic fit.

4. **Design the arrangement** (see `references/advanced-stem-mixing.md`)  
   - Plan a tempo arc.  
   - Decide vocal rides, drum beds, bass management, and “Other” melodic layers.  
   - Use multiple decks simultaneously (max ~3–4 sources).  
   - Tease vocals early; thin bass then drums before cuts; overlap joins.  
   - When available, time teases and layers to phrases whose chords and melody fit.

5. **Write the cue sheet** `sets/<mix-id>.py`  
   Follow the schema in the repo’s `backend/fableton/sets/plan.py` and `sets/example.py`. Include `TEMPO0`, `BPM`, `APPEARANCES`, optional `EVENTS`. Use precise stem masks (`"V---"`, `"-DB-"`, `"VDBO"`, etc.), volumes, `thin=True`, per-appearance `events` for mid-phrase stem or volume changes, and bus macros when useful.

6. **Check**  
   ```bash
   cd backend && uv run fableton set check ../sets/<mix-id>.py
   ```
   Fix every error (double-booked decks, load timing, tempo range, >8 phrases, etc.).

7. **Optional precut**  
   ```bash
   uv run fableton set precut ../sets/<mix-id>.py
   ```

8. **Play or bounce only when asked**  
   - `uv run fableton set play ../sets/<mix-id>.py` (requires Live)  
   - or `uv run fableton set bounce ...` for offline analysis.  
   Record with `RECORD = True` or the mix skill’s `record_mix.py` after a real play.

9. **Iterate from listening**  
   Hand the bounce or recording back with notes on loudness, vocal-over-bed, low-end holes, or key clashes, then revise the cue sheet.

## Key Commands Reference

| Command | Purpose |
|---------|---------|
| `sqlite3 data/fableton.db "..."` | Inspect tracks, BPM, Camelot, readiness |
| `uv run fableton set map ...` | Phrase energy / vocal / drop map |
| `uv run fableton set check ...` | Validate cue sheet |
| `uv run fableton set precut ...` | Pre-slice loops |
| `uv run fableton set play ...` | Perform through Live |
| `uv run fableton set bounce ...` | Offline render for analysis |

## Resources

- Advanced techniques, patterns, and anti-patterns: `references/advanced-stem-mixing.md`
- Full cue-sheet schema and Live fader math: see repo `backend/fableton/sets/plan.py` and README “Scripted sets”
- Example advanced arrangement: `assets/example_advanced_mix.py`
- Existing mix skill (track picking + VJ): `skills/fableton-mix/` in the repo

Always validate with `set check` before claiming a mix is ready. A passing check is necessary but not sufficient — listening decides quality.
