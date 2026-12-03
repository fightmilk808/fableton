"""Pick a ~20 minute tracklist from Fableton's library for one mix.

Reads the library database, keeps tracks whose stems and analysis are ready, skips anything
used in the last few mixes (from the ledger), then chains tracks by tempo and Camelot key so
the joins can overlap. The seed defaults to today's date, so a daily run is repeatable.

Usage:
    python pick_tracks.py --mix-id 2026-10-11 --out data/mixes/2026-10-11/tracklist.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import sqlite3
from pathlib import Path

from fabpaths import DATA  # noqa: E402
JOIN_OVERLAP_S = 16.0  # the outgoing deck carries one window under the next track (v5 joins)
MIN_S, MAX_S = 150, 420  # skip interludes and long edits


def camelot_distance(a: str | None, b: str | None) -> int:
    """0 same key, 1 adjacent on the wheel or relative major/minor, 2+ otherwise."""
    if not a or not b:
        return 3
    na, la = int(a[:-1]), a[-1]
    nb, lb = int(b[:-1]), b[-1]
    if la == lb:
        step = min((na - nb) % 12, (nb - na) % 12)
        return step
    return 1 if na == nb else 2 + min((na - nb) % 12, (nb - na) % 12)


def load_ledger(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"mixes": []}


def eligible(conn: sqlite3.Connection, recent_ids: set[int]) -> list[dict]:
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """SELECT id, title, artist, duration_s, bpm, camelot, first_downbeat_s
           FROM tracks
           WHERE stems_state = 'ready' AND analysis_state = 'ready' AND missing = 0
             AND bpm IS NOT NULL AND camelot IS NOT NULL"""
    ).fetchall()
    out = []
    for r in rows:
        if r["id"] in recent_ids or not (MIN_S <= (r["duration_s"] or 0) <= MAX_S):
            continue
        out.append(dict(r))
    return out


def chain(pool: list[dict], target_s: float, rng: random.Random) -> list[dict]:
    """Greedy chain: start on a random track, then take the nearest neighbour by tempo and key.

    Random tie-breaking inside the nearest few keeps two daily runs from producing the same
    list, while the tempo and key terms keep each join playable.
    """
    if not pool:
        return []
    rng.shuffle(pool)
    current = pool.pop(0)
    picked = [current]
    total = current["duration_s"]
    while pool and total < target_s:
        def cost(t: dict) -> float:
            tempo = abs(t["bpm"] - current["bpm"]) / 4.0
            return tempo + camelot_distance(current["camelot"], t["camelot"]) * 1.5

        pool.sort(key=cost)
        choices = pool[: min(4, len(pool))]
        nxt = rng.choice(choices)
        pool.remove(nxt)
        picked.append(nxt)
        total += nxt["duration_s"] - JOIN_OVERLAP_S
        current = nxt
    return picked


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mix-id", default=dt.date.today().isoformat())
    ap.add_argument("--minutes", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=None, help="Defaults to the mix id's date number")
    ap.add_argument("--lookback", type=int, default=6, help="Mixes whose tracks are skipped")
    ap.add_argument("--db", default=str(DATA / "fableton.db"))
    ap.add_argument("--ledger", default=str(DATA / "mixes" / "ledger.json"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ledger = load_ledger(Path(args.ledger))
    recent = {tid for m in ledger["mixes"][-args.lookback:] for tid in m["track_ids"]}
    seed = args.seed if args.seed is not None else int(args.mix_id.replace("-", ""))
    rng = random.Random(seed)

    conn = sqlite3.connect(args.db)
    try:
        pool = eligible(conn, recent)
    finally:
        conn.close()

    # One mix needs enough tracks: the chain stops when the target is reached.
    target_s = args.minutes * 60 + JOIN_OVERLAP_S * 4
    picked = chain(pool, target_s, rng)
    total_s = sum(t["duration_s"] for t in picked) - JOIN_OVERLAP_S * max(0, len(picked) - 1)
    if total_s < args.minutes * 60 * 0.9:
        raise SystemExit(
            f"Only {len(picked)} eligible tracks ({total_s/60:.1f} min). Need about {args.minutes:.0f}. "
            "Analyse or separate more tracks, or lower --lookback."
        )

    out = {
        "mix_id": args.mix_id,
        "seed": seed,
        "minutes": round(total_s / 60, 2),
        "tracks": picked,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"{len(picked)} tracks, {total_s/60:.1f} min, seed {seed} -> {args.out}")
    for i, t in enumerate(picked, 1):
        print(f"{i:>2}. #{t['id']:<3} {t['bpm']:>7.2f} {t['camelot']:<4} {t['artist']} - {t['title']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
