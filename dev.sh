#!/usr/bin/env bash
# Start the Fableton backend and front end for development.
set -euo pipefail
cd "$(dirname "$0")"
export FABLETON_DATA_DIR="${FABLETON_DATA_DIR:-$PWD/data}"
PORT="${FABLETON_PORT:-8765}"
if [ -f .env ]; then set -a; . ./.env; set +a; fi

(cd backend && uv sync -q)
(cd frontend && [ -d node_modules ] || npm ci --silent)

(cd backend && uv run uvicorn fableton.app:app --factory --host 0.0.0.0 --port "$PORT" --reload --no-access-log) &
BACK=$!
(cd frontend && npm run dev --silent) &
FRONT=$!
trap 'kill $BACK $FRONT 2>/dev/null' EXIT INT TERM

sleep 2
TOKEN="$(cat "$FABLETON_DATA_DIR/token" 2>/dev/null || true)"
IP="$(ipconfig getifaddr en0 2>/dev/null || hostname)"
echo
echo "Fableton (dev):  http://localhost:5173/?t=$TOKEN"
if [ -d frontend/dist ]; then
  echo "iPad:            http://$IP:$PORT/?t=$TOKEN"
else
  echo "iPad:            run 'cd frontend && npm run build' once, then open http://$IP:$PORT/?t=$TOKEN"
fi
echo
wait
