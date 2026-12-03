#!/usr/bin/env bash
# Daily Fableton remix: pick a lead and its beds, and render a fallback VJ loop for each.
# The cue sheet is written by the agent (references/remix.md), checked, bounced and mastered (SKILL.md, Daily remix).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="${FABLETON_REPO:-$(cd "$HERE/../../.." && pwd)}"
PY="${FABLETON_PY:-$REPO/backend/.venv/bin/python}"
MIX_ID="${1:-$(date +%F)-remix}"
OUT="$REPO/data/mixes/$MIX_ID"
shift || true

mkdir -p "$OUT"
"$PY" "$HERE/pick_remix.py" --mix-id "$MIX_ID" --out "$OUT/remix.json" "$@"
"$PY" "$HERE/vj_loops.py" --tracklist "$OUT/remix.json" --out "$REPO/data/vj/$MIX_ID"
echo "remix:  $OUT/remix.json"
echo "loops:  $REPO/data/vj/$MIX_ID"
