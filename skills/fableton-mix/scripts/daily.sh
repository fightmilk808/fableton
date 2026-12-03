#!/usr/bin/env bash
# Daily Fableton mix: pick the tracklist and render its VJ loops.
# The cue sheet is written by the agent (see SKILL.md), then checked with `fableton set check`.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="${FABLETON_REPO:-$(cd "$HERE/../../.." && pwd)}"
PY="${FABLETON_PY:-$REPO/backend/.venv/bin/python}"
MIX_ID="${1:-$(date +%F)}"
OUT="$REPO/data/mixes/$MIX_ID"

mkdir -p "$OUT"
python3 "$HERE/pick_tracks.py" --mix-id "$MIX_ID" --out "$OUT/tracklist.json"
"$PY" "$HERE/vj_loops.py" --tracklist "$OUT/tracklist.json" --out "$REPO/data/vj/$MIX_ID"
echo "tracklist: $OUT/tracklist.json"
echo "loops:     $REPO/data/vj/$MIX_ID"
