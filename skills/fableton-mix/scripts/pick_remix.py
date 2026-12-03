"""Pick one daily remix: a lead record whose vocal is the thread, and two or three beds to carry it.

A remix is one record reflipped (the "All The Things She Said reflip" idea, 2026-10-12): its vocal rides other records'
drums and bass, its own beat comes back at the end. The lead must have a real vocal and be a good copy; each bed must sit
within 4% of the lead's tempo (no vocal more than 4% off its own tempo) and within one step on the Camelot wheel, and have
drums and bass to stand on. A lead's vocal stem must sit within 10.5 dB of the whole record (vocal-forward records measure
-6.5 to -10.2; bass tracks -12.7 and lower). Any track whose drums drift against its library grid by more than 12 ms per
8 bars (Steady Mobbin: 26) is skipped, since its vocal or beat would flam against the others. Pitch is only a first filter
here; the cue sheet still checks roots with chroma.

Leads are never reused (every lead in the ledger is skipped). Beds skip the last two recorded entries and pay a penalty
inside the last six. The seed is the id's date, so a run is repeatable.

Usage:
    python pick_remix.py --mix-id 2026-10-18-remix --out data/mixes/2026-10-18-remix/remix.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
from pathlib import Path

import numpy as np
import soundfile as sf

from fabpaths import DATA, EXCLUDE_ARTISTS, phrases  # noqa: E402
# Track ids in your library that are bad copies or that you never want: never a lead or a bed.
BAD_IDS: set[int] = set()
# Radio edits whose beat is fine but whose vocal has blanks: beds only.
BEDS_ONLY: set[int] = set()
MIN_S, MAX_S = 120, 420
MAX_TEMPO_OFF = 0.04
VOCAL_MIN_DB = -30.0  # vocal stem RMS over the record; quieter means no real vocal or a bad copy
FULL_MIN_DB = -20.0   # the record's stems summed; bad copies sit near -28
GROOVE_MIN_DB = -24.0  # a bed's drums + bass
LEAD_MIN_SHARE = -10.5  # lead vocal stem minus the whole record, dB
BED_MIN_BASS_SHARE = -8.0  # a bed's bass stem minus the whole record, dB (Risingson's remix: -27.5, no bass)
MAX_DRIFT_MS = 12.0  # drums against the grid, ms per 8-bar phrase


def camelot_distance(a: str | None, b: str | None) -> int:
    """0 same key, 1 adjacent on the wheel or relative major/minor, 2+ otherwise."""
    if not a or not b:
        return 3
    na, la = int(a[:-1]), a[-1]
    nb, lb = int(b[:-1]), b[-1]
    if la == lb:
        return min((na - nb) % 12, (nb - na) % 12)
    return 1 if na == nb else 2 + min((na - nb) % 12, (nb - na) % 12)


def song_key(t: dict) -> str:
    """The song a row is, so two copies of one record count as one (55 and 61 are both Drop It Like It's Hot)."""
    title = re.sub(r"[\(\[].*?[\)\]]", "", t["title"].lower())
    if not t.get("artist") and " - " in title:
        title = title.split(" - ", 1)[1]
    title = re.sub(r" - .*$", "", title)
    return re.sub(r"[^a-z0-9]", "", title)


def excluded(t: dict) -> bool:
    """An artist in EXCLUDE_ARTISTS (environment), matched in the artist or title."""
    text = f"{t.get('artist') or ''} {t['title']}".lower()
    return any(a in text for a in EXCLUDE_ARTISTS)


def rms_db(path: Path, seconds: float = 90.0) -> float:
    """RMS of a stem over a stretch from its middle (fast enough to run on a handful of candidates)."""
    info = sf.info(str(path))
    n = int(min(seconds, info.duration) * info.samplerate)
    start = max(0, int(info.frames / 2 - n / 2))
    y, _ = sf.read(str(path), start=start, frames=n, dtype="float32")
    y = y.mean(axis=1) if y.ndim > 1 else y
    return float(20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-9))


def stem_levels(t: dict) -> dict:
    d = Path(t["stems_dir"])
    lv = {s: rms_db(d / f"{s}.wav") for s in ("vocals", "drums", "bass", "other")}
    lv["full"] = float(10 * np.log10(sum(10 ** (v / 10) for v in lv.values())))
    lv["groove"] = float(10 * np.log10(10 ** (lv["drums"] / 10) + 10 ** (lv["bass"] / 10)))
    return {k: round(v, 1) for k, v in lv.items()}


def drum_drift(t: dict) -> tuple[float, float]:
    """(median offset ms, drift ms per 8-bar phrase) of the drum stem against the library grid, from each phrase start."""
    import librosa

    y, sr = sf.read(str(Path(t["stems_dir"]) / "drums.wav"), dtype="float32")
    y = y.mean(axis=1) if y.ndim > 1 else y
    hop = 64
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, aggregate=np.median)
    times = np.arange(len(env)) * hop / sr
    eighth = 30.0 / float(t["bpm"])
    lags = np.arange(-eighth / 2, eighth / 2, 0.002)
    starts = list(phrases(t))
    grid0 = float(t["first_downbeat_s"])
    offs, pos = [], []
    for p in starts:
        k = round((p - grid0) / (16 * eighth * 4))  # keep phrases on the 8-bar grid, skip the analyser's extra anchors
        if abs(grid0 + k * 64 * eighth - p) > 0.01:
            continue
        g = np.arange(p, p + 64 * eighth, eighth)
        g = g[g < len(y) / sr - 0.2]
        if len(g) < 32:
            continue
        sc = np.array([np.interp(g + lag, times, env).sum() for lag in lags])
        if sc.max() < 1.3 * sc.mean():  # no clear beat: a drumless or near-drumless phrase
            continue
        offs.append(lags[int(np.argmax(sc))] * 1000)
        pos.append(k)
    if len(offs) < 4:
        return 0.0, 0.0
    un = np.unwrap(np.array(offs) / (eighth * 1000) * 2 * np.pi) / (2 * np.pi) * eighth * 1000
    slope = float(np.polyfit(pos, un, 1)[0])
    return round(float(np.median(offs)), 1), round(slope, 1)


def tempo_fit(lead_bpm: float, bed_bpm: float) -> tuple[float, float]:
    """(how far off, ratio used): the bed at its own tempo, or doubled/halved (a half-time record)."""
    best = min(((abs(bed_bpm * r / lead_bpm - 1), r) for r in (1.0, 2.0, 0.5)), key=lambda x: x[0])
    return best


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mix-id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--beds", type=int, default=3)
    ap.add_argument("--exclude", type=int, nargs="*", default=[], help="Track ids to skip (a lead that failed a check)")
    ap.add_argument("--seed", type=int, default=None, help="Defaults to the id's date digits")
    ap.add_argument("--db", default=str(DATA / "fableton.db"))
    ap.add_argument("--ledger", default=str(DATA / "mixes" / "ledger.json"))
    args = ap.parse_args()

    ledger = json.loads(Path(args.ledger).read_text()) if Path(args.ledger).exists() else {"mixes": []}
    used_leads = {m["lead"] for m in ledger["mixes"] if m.get("lead")}
    last2 = {tid for m in ledger["mixes"][-2:] for tid in m["track_ids"]}
    last6 = {tid for m in ledger["mixes"][-6:] for tid in m["track_ids"]}
    seed = args.seed if args.seed is not None else int(re.sub(r"\D", "", args.mix_id)[:8])
    rng = random.Random(seed)

    conn = sqlite3.connect(args.db)
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute(
        """SELECT id, title, artist, duration_s, bpm, camelot, first_downbeat_s, stems_dir, phrase_s FROM tracks
           WHERE stems_state = 'ready' AND analysis_state = 'ready' AND missing = 0
             AND bpm IS NOT NULL AND camelot IS NOT NULL""")]
    conn.close()
    skip = BAD_IDS | set(args.exclude)
    pool = [t for t in rows if t["id"] not in skip and not excluded(t) and t["phrase_s"] and MIN_S <= (t["duration_s"] or 0) <= MAX_S]

    used_songs = {song_key(t) for t in rows if t["id"] in used_leads}
    leads = [t for t in pool if t["id"] not in used_leads and t["id"] not in last2 and t["id"] not in BEDS_ONLY
             and song_key(t) not in used_songs]
    rng.shuffle(leads)
    tried = []
    for lead in leads[:25]:
        lv = stem_levels(lead)
        if lv["vocals"] < VOCAL_MIN_DB or lv["full"] < FULL_MIN_DB or lv["vocals"] - lv["full"] < LEAD_MIN_SHARE:
            tried.append(f"#{lead['id']} {lead['title'][:30]}: vocal {lv['vocals']} / full {lv['full']} dB")
            continue
        lead_off, lead_drift = drum_drift(lead)
        if abs(lead_drift) > MAX_DRIFT_MS:
            tried.append(f"#{lead['id']} {lead['title'][:30]}: drums drift {lead_drift} ms per 8 bars")
            continue
        cands = []
        for b in pool:
            if b["id"] == lead["id"] or b["id"] in last2 or (b["artist"] and b["artist"] == lead["artist"]) \
                    or song_key(b) == song_key(lead):
                continue
            off, ratio = tempo_fit(lead["bpm"], b["bpm"])
            key = camelot_distance(lead["camelot"], b["camelot"])
            if off > MAX_TEMPO_OFF or key > 1:
                continue
            score = off * 25 + key + (1.5 if ratio != 1.0 else 0) + (2.0 if b["id"] in last6 else 0) + rng.random() * 1.5
            cands.append((score, off, ratio, key, b))
        cands.sort(key=lambda c: c[0])
        beds = []
        for score, off, ratio, key, b in cands[:12]:
            blv = stem_levels(b)
            if blv["groove"] < GROOVE_MIN_DB or blv["full"] < FULL_MIN_DB or blv["bass"] - blv["full"] < BED_MIN_BASS_SHARE:
                continue
            b_off, b_drift = drum_drift(b)
            if abs(b_drift) > MAX_DRIFT_MS:
                continue
            beds.append(dict(b, tempo_off_pct=round(off * 100, 1), tempo_ratio=ratio, key_distance=key, levels=blv,
                             drum_offset_ms=b_off, drum_drift_ms_per_phrase=b_drift))
            if len(beds) == args.beds:
                break
        if len(beds) >= 2:
            break
        tried.append(f"#{lead['id']} {lead['title'][:30]}: {len(beds)} bed(s) within 4% and one key step")
    else:
        raise SystemExit("No lead with two usable beds. Tried:\n  " + "\n  ".join(tried))

    lead = dict(lead, levels=lv, drum_offset_ms=lead_off, drum_drift_ms_per_phrase=lead_drift)
    halftime = any(b["tempo_ratio"] != 1.0 for b in beds)
    out = {
        "mix_id": args.mix_id,
        "kind": "remix",
        "seed": seed,
        "lead": lead,
        "beds": beds,
        "session_bpm_hint": round(lead["bpm"], 2),
        "halftime": halftime,
        "note": ("Bed tempo_ratio 2.0/0.5 means a half-time pairing: cut the lead's vocal as raw clips (cutclip.py) "
                 "at the session tempo, since a library load needs 0.78-1.45 x its BPM.") if halftime else "",
        "skipped_leads": tried,
        "tracks": [lead] + beds,  # vj_loops.py reads this
    }
    for t in out["tracks"]:
        t.pop("stems_dir", None)
        t.pop("phrase_s", None)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"remix {args.mix_id} (seed {seed}) -> {args.out}")
    print(f"  lead #{lead['id']:<4} {lead['bpm']:7.2f} {lead['camelot']:<4} {lead['artist']} - {lead['title']}  "
          f"(vocal {lv['vocals']} dB, share {lv['vocals'] - lv['full']:.1f}, drums {lead_off:+.0f} ms, drift {lead_drift:+.1f})")
    for b in beds:
        print(f"  bed  #{b['id']:<4} {b['bpm']:7.2f} {b['camelot']:<4} {b['artist']} - {b['title']}  "
              f"(off {b['tempo_off_pct']}%{' x' + str(b['tempo_ratio']) if b['tempo_ratio'] != 1.0 else ''}, key +{b['key_distance']}, "
              f"drums {b['drum_offset_ms']:+.0f} ms, drift {b['drum_drift_ms_per_phrase']:+.1f})")
    for s in tried:
        print(f"  skipped lead {s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
