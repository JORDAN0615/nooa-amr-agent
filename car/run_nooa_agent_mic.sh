#!/usr/bin/env bash
# Auto-restart runner for NOOA Agent + Web UI on MIC-732.
# Connects to local rosbridge (ws://127.0.0.1:9090) and local ui_video_node (http://127.0.0.1:8096)
# so Wi-Fi AP roaming never drops /tf, /visual_slam/status, or Nav2 control.
# Listens on port 8766 by default (8765 is occupied by foxglove_bridge on MIC-732).
#
# Usage (on MIC-732):
#   nohup bash ~/nooa-lab/car/run_nooa_agent_mic.sh </dev/null >> /tmp/nooa_ui_mic.log 2>&1 &
set -uo pipefail

export PATH="$HOME/.local/bin:$PATH"
export NOOA_DETECTOR_URL="${NOOA_DETECTOR_URL:-http://127.0.0.1:8095}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST="${NOOA_UI_HOST:-0.0.0.0}"
PORT="${NOOA_UI_PORT:-8766}"
URL="${NOOA_ROSBRIDGE_URL:-ws://127.0.0.1:9090}"
LOCK_FILE="/tmp/nooa_agent_mic.lock"
RESTART_DELAY_S="${NOOA_RESTART_DELAY_S:-2}"

exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] nooa_agent_mic watchdog already running (lock $LOCK_FILE held); exiting."
  exit 0
fi

STOPPING=0
CHILD_PID=""

stop_agent() {
  STOPPING=1
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] nooa_agent_mic received stop signal; shutting down..."
  if [[ -n "$CHILD_PID" ]] && kill -0 "$CHILD_PID" 2>/dev/null; then
    kill "$CHILD_PID" 2>/dev/null || true
    wait "$CHILD_PID" 2>/dev/null || true
  fi
  exit 0
}

trap stop_agent TERM INT

cd "$ROOT"
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] nooa_agent_mic watchdog started (root=$ROOT listen=$HOST:$PORT rosbridge=$URL)"

while [[ $STOPPING == 0 ]]; do
  echo "=== [$(date -u +%Y-%m-%dT%H:%M:%SZ)] starting frontend.server on http://$HOST:$PORT (url=$URL) ==="
  nice -n 10 uv run --no-sync python -m frontend.server \
    --host "$HOST" \
    --port "$PORT" \
    --url "$URL" \
    ${NOOA_EXTRA_ARGS:-} &
  CHILD_PID=$!
  wait "$CHILD_PID"
  RC=$?
  CHILD_PID=""

  [[ $STOPPING == 1 ]] && break
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] frontend.server exited (rc=$RC); restarting in ${RESTART_DELAY_S}s..."
  sleep "$RESTART_DELAY_S"
done
