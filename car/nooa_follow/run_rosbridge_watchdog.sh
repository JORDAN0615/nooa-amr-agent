#!/usr/bin/env bash
# Auto-restart watchdog for rosbridge_websocket (+ rosapi) inside the Isaac ROS container on MIC-732.
# Recovers automatically from ROS 2 Humble rosbridge crashes (e.g. RCLError: action client pointer is invalid),
# INCLUDING the case where rosbridge_websocket dies while ros2 launch + rosapi_node stay alive.
#
# Usage (on MIC-732):
#   nohup bash ~/nooa_follow/run_rosbridge_watchdog.sh </dev/null >> /tmp/rosbridge_watchdog.log 2>&1 &
set -uo pipefail

CONTAINER="${ISAAC_CONTAINER:-isaac_ros_dev-aarch64-saetest3-container}"
PORT="${ROSBRIDGE_PORT:-9090}"
LOG_FILE="${ROSBRIDGE_LOG:-/tmp/rosbridge.log}"
LOCK_FILE="/tmp/rosbridge_watchdog.lock"
RESTART_DELAY_S="${ROSBRIDGE_RESTART_DELAY_S:-2}"
STARTUP_GRACE_S="${ROSBRIDGE_STARTUP_GRACE_S:-12}"

exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] rosbridge watchdog already running (lock $LOCK_FILE held); exiting."
  exit 0
fi

STOPPING=0
CHILD_PID=""

cleanup_container_rosbridge() {
  docker exec -u admin "$CONTAINER" bash -c "
    pkill -INT -f '[r]osbridge_server/rosbridge_websocket' || true
    pkill -INT -f '[r]osapi/rosapi_node' || true
    pkill -TERM -f '[r]osbridge_websocket_launch.xml' || true
  " 2>/dev/null || true
  sleep 1
  docker exec -u admin "$CONTAINER" bash -c "
    pkill -KILL -f '[r]osbridge_server/rosbridge_websocket' || true
    pkill -KILL -f '[r]osapi/rosapi_node' || true
    pkill -KILL -f '[r]osbridge_websocket_launch.xml' || true
  " 2>/dev/null || true
}

rosbridge_healthy() {
  pgrep -f '[r]osbridge_server/rosbridge_websocket' >/dev/null 2>&1 \
    && ss -tln 2>/dev/null | grep -qE ":${PORT}[[:space:]]"
}

stop_rosbridge() {
  STOPPING=1
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] watchdog received stop signal; terminating rosbridge..."
  if [[ -n "$CHILD_PID" ]] && kill -0 "$CHILD_PID" 2>/dev/null; then
    kill "$CHILD_PID" 2>/dev/null || true
  fi
  cleanup_container_rosbridge
  exit 0
}

trap stop_rosbridge TERM INT

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] rosbridge watchdog started (container=$CONTAINER port=$PORT log=$LOG_FILE)"

while [[ $STOPPING == 0 ]]; do
  if ! docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null | grep -q true; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] container $CONTAINER not running; retrying in 3s..."
    sleep 3
    continue
  fi

  # If a healthy rosbridge_websocket is already running (e.g. started before watchdog), monitor it without disruption.
  if rosbridge_healthy; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] existing healthy rosbridge_websocket detected; monitoring..."
    while [[ $STOPPING == 0 ]] && rosbridge_healthy; do
      sleep 2
    done
    [[ $STOPPING == 1 ]] && break
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] existing rosbridge_websocket became unhealthy; cleaning up and restarting in ${RESTART_DELAY_S}s..."
    cleanup_container_rosbridge
    sleep "$RESTART_DELAY_S"
    continue
  fi

  # Clean any orphaned rosapi / launch processes before starting fresh
  cleanup_container_rosbridge

  TS="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "=== [$TS] starting rosbridge_websocket on port $PORT ===" >> "$LOG_FILE"
  echo "[$TS] launching rosbridge_websocket (port=$PORT)..."

  docker exec -u admin \
    -e ROS_DOMAIN_ID=99 \
    -e FASTRTPS_DEFAULT_PROFILES_FILE=/usr/local/share/middleware_profiles/rtps_udp_profile.xml \
    "$CONTAINER" \
    bash -c "source /opt/ros/humble/setup.bash && exec ros2 launch rosbridge_server rosbridge_websocket_launch.xml port:=$PORT" \
    >> "$LOG_FILE" 2>&1 &
  CHILD_PID=$!

  # Wait up to STARTUP_GRACE_S for rosbridge_websocket to bind PORT
  READY=0
  for ((i=0; i<STARTUP_GRACE_S; i++)); do
    [[ $STOPPING == 1 ]] && break
    if ! kill -0 "$CHILD_PID" 2>/dev/null; then
      break
    fi
    if rosbridge_healthy; then
      READY=1
      break
    fi
    sleep 1
  done

  if [[ $STOPPING == 1 ]]; then
    break
  fi

  if [[ $READY == 1 ]]; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] rosbridge_websocket healthy on port $PORT"
    while [[ $STOPPING == 0 ]] && kill -0 "$CHILD_PID" 2>/dev/null && rosbridge_healthy; do
      sleep 2
    done
  else
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] rosbridge_websocket failed to become healthy within ${STARTUP_GRACE_S}s"
  fi

  [[ $STOPPING == 1 ]] && break

  # Tear down child + any lingering rosapi_node before restarting
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] rosbridge_websocket down; tearing down launch & restarting in ${RESTART_DELAY_S}s..."
  echo "=== [$(date -u +%Y-%m-%dT%H:%M:%SZ)] watchdog detected rosbridge_websocket down; restarting ===" >> "$LOG_FILE"
  if kill -0 "$CHILD_PID" 2>/dev/null; then
    kill "$CHILD_PID" 2>/dev/null || true
  fi
  cleanup_container_rosbridge
  wait "$CHILD_PID" 2>/dev/null || true
  CHILD_PID=""
  sleep "$RESTART_DELAY_S"
done
