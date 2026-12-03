---
description: "Advanced stem-mixing patterns, layering rules, transition techniques, volume math, and anti-patterns for Fableton cue sheets. Read when designing arrangements that go beyond basic track-to-track mixes."
connections: []
---

# Advanced Stem Mixing for Fableton

Treat each track as four independent, loopable stems. The power comes from selective muting, multi-deck layering, and precise timing of stem changes relative to phrase boundaries.

## Harmonic & Melodic Analysis (next-level mixing)

When chord and melody data exist for a track (stored as JSON in the library after the optional analysis pass), use them instead of relying only on global Camelot key and energy phrases.

### What the data looks like
- **Chords** (from madmom DeepChroma on the Other stem or harmonic content): list of `(start_s, end_s, label)` e.g. `[(0.0, 4.2, "C:maj"), (4.2, 8.1, "Am"), ...]`
- **Melody** (from basic-pitch on the Vocals stem): MIDI-like note events with pitch, start, end, velocity. Use for contour, range, and density.

### How to use it for better mixes
- **Progression matching**: Prefer tracks whose main phrases share the same or complementary progression (I–V, vi–IV, relative major/minor, etc.). Avoid stacking phrases whose simultaneous chords clash (e.g. major vs minor of the same root without intent).
- **Vocal tease timing**: Place a `stems="V---"` tease only over phrases where the vocal melody notes fit the bed’s current chords (or the relative key). Skip phrases where the melody is sparse or the chords are dense and dissonant.
- **Other stem as counter-melody**: When the Other stem’s basic-pitch notes are sparse and sit in a different register, use it as a melodic layer under a vocal or drum bed.
- **Drop detection**: Phrases with high chord density + strong melody activity are usually the “main” sections; low density + no melody are better for breakdowns or atmosphere.
- **Pitch shift decisions**: If two tracks are a semitone apart but their chord roots align after a +1 shift, prefer the shift over forcing a Camelot-only match.

### Fallback
If chord/melody data is missing, fall back to Camelot + phrase energy as before. Note the absence and suggest running the harmonic analysis pass.

## Core Principles

- **Never more than 3–4 active sources.** Two beds + one vocal is the sweet spot; a fourth only for short fills or effects.
- **Vocals are sacred.** Isolate them (`"V---"`) for rides and teases. Do not stack two competing lead vocals.
- **Drums define the groove.** Keep one clear drum source; use a second only for fills or half-time contrast.
- **Bass is mono and fragile.** One bass stem at a time. Drop bass (then drums) before a cut (`thin=True`).
- **Other is the secret sauce.** Use it for melodic counterpoint, atmosphere, or chopped hooks.
- **Tempo changes only in thin or drumless moments.**
- **Key compatibility first.** Prefer Camelot neighbours. Pitch shifts of ±1–2 semitones are acceptable; larger jumps need a reason.

## Stem Masks Cheat Sheet

| Mask | Meaning | Typical use |
|------|---------|-------------|
| `VDBO` | Full track | Opener, main section |
| `V---` | Vocals only | Tease, ride, acapella |
| `-DB-` | Drums + Bass | Bed under another vocal |
| `--B-` | Bass only | Sub layer, breakdown |
| `-D--` | Drums only | Groove keep, fill |
| `VD-O` | No bass | Pre-drop, thin-out start |
| `---O` | Other only | Atmosphere, melody |
| `----` | Silence | Hard cut or stop |

## Arrangement Patterns

### 1. Vocal Tease → Full Entry
```python
# Window N-1: tease vocal over previous bed
dict(name="Tease", deck=4, track=NEXT, start=N-1, phrases=[0], stems="V---", vol=0.88),
# Window N: full track lands, previous thins out
dict(name="Main", deck=1, track=NEXT, start=N, phrases=[0,1,2], vol=0.80),
```

### 2. Double Bed (Drums of A + Bass/Other of B)
```python
dict(name="A drums", deck=0, track=A, start=W, phrases=[2,3], stems="-D--", vol=0.75),
dict(name="B bed", deck=1, track=B, start=W, phrases=[1,2], stems="--BO", vol=0.72),
dict(name="A vocal", deck=4, track=A, start=W+1, phrases=[1], stems="V---", vol=0.85),
```

### 3. Breakdown via Thin + Other
```python
dict(..., thin=True),  # auto-mutes bass then drums last 2 bars
# or explicit events:
events=[(0, 16, "stems", "VD-O"), (0, 24, "stems", "V---")]
```

### 4. Mid-Phrase Stem Flip (using appearance events)
```python
dict(
    name="Flip",
    deck=2, track=T, start=10, phrases=[3],
    stems="VDBO", vol=0.80,
    events=[
        (0, 8, "stems", "-DB-"),   # drop vocal halfway
        (0, 16, "vol", 0.70),
        (0, 24, "stems", "VDBO"),  # bring it back
    ],
)
```

### 5. Bus Macro for Filter Sweep or Delay Throw
Requires the deck bus with Kamoni Live Strip (from `fableton live-buses`).
```python
events=[(0, 12, "macro", ("Filter Freq", 40)), (0, 28, "macro", ("Filter Freq", 100))]
```

## Volume & Loudness

- Live fader near the top ≈ 37 dB/unit; **0.85 ≈ 0 dB**.
- Typical levels:
  - Main bed: 0.78–0.82
  - Vocal ride: 0.84–0.88
  - Under-layer: 0.70–0.76
  - Tease: 0.80–0.85
- Target master true peak < −1 dB. Stacked stems clip easily.
- When two beds overlap, drop the outgoing to ~−6 dB (≈ 0.68–0.72).

## Tempo & Phrase Rules

- Sections are 8 or 16 bars only.
- 32-bar ideas = two consecutive 16-bar entries.
- Tempo events only while drums are muted or thin.
- Check `fableton set map` for silent openings; skip those phrases.

## Anti-Patterns (Do Not)

- Stacking two full drum stems.
- Leaving bass on during a thin-out or major key change.
- Launching a phrase that the map shows as empty or silent.
- Using more than 8 distinct phrases per deck (hard limit).
- Tempo jumps > 8 BPM without a breakdown.
- Ignoring the check output.

## Checklist Before Claiming “Ready”

- [ ] Every appearance has a verified non-silent phrase.
- [ ] No deck double-booked.
- [ ] At most 3–4 simultaneous sources in any window.
- [ ] Vocals never compete.
- [ ] Bass is single-source.
- [ ] Thin-outs or explicit stem drops before cuts.
- [ ] `fableton set check` passes cleanly.
- [ ] Tempo arc is smooth and changes only in thin moments.

Load this file when the user wants a mix that goes beyond simple track sequencing.
