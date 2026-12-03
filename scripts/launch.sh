#!/usr/bin/env bash
# Launch Zone Watch: start the server (which also serves the web client),
# wait until it responds, then open the monitor page in the default browser.
#
# Usage: scripts/launch.sh [--no-browser]
# Env:   HOST / PORT override .env (defaults 127.0.0.1:8000).

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

OPEN_BROWSER=1
for arg in "$@"; do
  case "$arg" in
    --no-browser) OPEN_BROWSER=0 ;;
    -h|--help) sed -n '2,7p' "$0"; exit 0 ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done

PY="$ROOT/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "No virtualenv found at .venv. Set it up with:" >&2
  echo "  python3.13 -m venv .venv && .venv/bin/pip install -e '.[dev]'" >&2
  exit 1
fi

# Read a key from .env unless it's already set in the environment.
env_value() {
  local key="$1" default="$2" val=""
  if [[ -f .env ]]; then
    val="$(grep -E "^${key}=" .env | tail -1 | cut -d= -f2- | tr -d '"'"'" || true)"
  fi
  echo "${val:-$default}"
}
HOST="${HOST:-$(env_value HOST 127.0.0.1)}"
PORT="${PORT:-$(env_value PORT 8000)}"
export HOST PORT

BROWSE_HOST="$HOST"
[[ "$HOST" == "0.0.0.0" ]] && BROWSE_HOST="127.0.0.1"
URL="http://${BROWSE_HOST}:${PORT}"

if lsof -ti "tcp:${PORT}" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Port ${PORT} is already in use. Stop the other process or set PORT." >&2
  exit 1
fi

"$PY" -m app &
SERVER_PID=$!

# SIGTERM rather than SIGINT: on Ctrl-C the server already got SIGINT from the
# terminal, and a second SIGINT makes uvicorn force-quit without draining.
cleanup() {
  if kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup INT TERM EXIT

echo "Starting Zone Watch on ${URL} ..."
for _ in $(seq 1 60); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "Server exited during startup." >&2
    exit 1
  fi
  if curl -fs -o /dev/null "${URL}/"; then
    echo "Server is up: ${URL}"
    [[ "$OPEN_BROWSER" == 1 ]] && open "$URL"
    break
  fi
  sleep 0.5
done

wait "$SERVER_PID"
