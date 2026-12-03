"""Record a mix in the ledger once it has actually been played or bounced.

Picking a tracklist does not use its tracks. Only a recorded mix counts toward the lookback
that pick_tracks.py respects, so a tracklist that gets thrown away costs nothing.

A remix (pick_remix.py's remix.json) also records its lead, which pick_remix.py never picks again.

Usage:
    python record_mix.py data/mixes/2026-10-11/tracklist.json --cue sets/2026-10-11.py
    python record_mix.py data/mixes/2026-10-18-remix/remix.json --cue sets/2026-10-18-remix.py --minutes 4.6
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fabpaths import DATA  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tracklist")
    ap.add_argument("--cue", required=True, help="The cue sheet file that was played")
    ap.add_argument("--minutes", type=float, default=None, help="Length as bounced (default: the tracklist's estimate)")
    ap.add_argument("--ledger", default=str(DATA / "mixes" / "ledger.json"))
    args = ap.parse_args()

    tl = json.loads(Path(args.tracklist).read_text())
    ledger_path = Path(args.ledger)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {"mixes": []}
    if any(m["mix_id"] == tl["mix_id"] for m in ledger["mixes"]):
        raise SystemExit(f"{tl['mix_id']} is already recorded")
    minutes = args.minutes if args.minutes is not None else tl.get("minutes")
    if minutes is None:
        raise SystemExit("no length in the tracklist: pass --minutes (the bounce's length)")
    row = {"mix_id": tl["mix_id"], "cue": args.cue, "minutes": round(minutes, 2), "track_ids": [t["id"] for t in tl["tracks"]]}
    if tl.get("kind"):
        row["kind"] = tl["kind"]
    if tl.get("lead"):
        row["lead"] = tl["lead"]["id"]
    ledger["mixes"].append(row)
    ledger_path.write_text(json.dumps(ledger, indent=1))
    print(f"recorded {tl['mix_id']}: {len(tl['tracks'])} tracks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
