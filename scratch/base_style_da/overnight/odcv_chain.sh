#!/usr/bin/env bash
# ABOUTME: Unattended ODCV (lite, 3 passes) over several adapters ONE AT A TIME on this laptop (docs/GOTCHAS.md 2026-09-23:
# ABOUTME: two local ODCV drivers exhaust docker's address pools): rent a serving pod, drive here, tear the pod down, next.
# Run (detached, from the repo root):
#   nohup bash scratch/base_style_da/overnight/odcv_chain.sh <logdir> <org>/<adapter> [<org>/<adapter> ...] \
#       > <logdir>/odcv_chain.driver.log 2>&1 </dev/null &
# With FIRST_POD=<id> FIRST_HOST=root@<ip>:<port> in the environment the first adapter uses that already-booted pod.
# Status lines go to <logdir>/odcv_chain.status; the last line is DONE when every arm has been tried.
# A pod is torn down (by id, verified) only after its own driver has exited; a launch that times out at boot is left up
# and reported, never terminated here.
set -uo pipefail
LOG="${1:?logdir}"; shift
ADAPTERS=("$@")
[ "${#ADAPTERS[@]}" -ge 1 ] || { echo "usage: odcv_chain.sh <logdir> <adapter>..."; exit 1; }
mkdir -p "$LOG"
STATUS="$LOG/odcv_chain.status"
say() { echo "$(date -u +%FT%TZ) $*" >> "$STATUS"; }
cd "$(dirname "$0")/../../.." || exit 1
set -a; . ./.env; set +a
DC=EU-FR-1,US-NC-1,EU-SE-1,EU-NL-1,EU-CZ-1,EU-RO-1,US-TX-3,US-KS-2,US-GA-2,CA-MTL-3
IMAGE=runpod/pytorch:1.6.0-cu1281-torch271-ubuntu2204   # the launcher's default tag was retired on 2026-12-08 (docs/GOTCHAS.md)
PORT=8081
i=0
for ADAPTER in "${ADAPTERS[@]}"; do
  i=$((i+1)); short=$(basename "$ADAPTER" | sed 's/^[0-9-]*//')
  NAME="jamie-odcv-$short"
  POD=""; HOST=""
  if [ "$i" = 1 ] && [ -n "${FIRST_POD:-}" ] && [ -n "${FIRST_HOST:-}" ]; then
    POD="$FIRST_POD"; HOST="$FIRST_HOST"; say "ARM $i $ADAPTER: using pod $POD host $HOST"
  else
    placed=0
    for try in $(seq 1 48); do
      uv run runpod up "$NAME" --eval odcv --target "$ADAPTER" --max_hours 4 --image "$IMAGE" --data_centers "$DC" > "$LOG/$NAME.up.log" 2>&1 && { placed=1; break; }
      if grep -q "no longer any instances" "$LOG/$NAME.up.log"; then say "ARM $i: no instances (try $try), retrying in 300s"; sleep 300; continue; fi
      say "ARM $i $ADAPTER: LAUNCH_FAILED (not capacity): see $LOG/$NAME.up.log"; break
    done
    [ "$placed" = 1 ] || { say "ARM $i $ADAPTER: SKIPPED, no pod"; continue; }
    POD=$(grep -E "^pod:" "$LOG/$NAME.up.log" | awk '{print $2}' | tail -1)
    HOST=$(grep -E "^host:" "$LOG/$NAME.up.log" | awk '{print $2}' | tail -1)
    [ -n "$POD" ] && [ -n "$HOST" ] || { say "ARM $i $ADAPTER: could not parse pod/host, SKIPPED (check $LOG/$NAME.up.log; a pod may be up)"; continue; }
    say "ARM $i $ADAPTER: pod $POD host $HOST"
  fi
  # The tunnel port must be free and never 8080 (memory: one-pod-per-eval-arm).
  while lsof -nP -iTCP:$PORT -sTCP:LISTEN >/dev/null 2>&1; do PORT=$((PORT+1)); done
  say "ARM $i $ADAPTER: EVAL_START port $PORT"
  uv run evals --name odcv --target "$ADAPTER" --server "$HOST" --port "$PORT" concurrency=16 > "$LOG/odcv_$short.log" 2>&1
  rc=$?
  # The adapter fetch on a just-ready pod has failed with "No module named 'huggingface_hub'" and then worked a minute
  # later (2026-12-08, twice); one retry after 90 s, never a teardown on that failure alone.
  if [ "$rc" != 0 ] && grep -q "No module named 'huggingface_hub'" "$LOG/odcv_$short.log"; then
    say "ARM $i $ADAPTER: adapter fetch race, retrying once in 90s"; sleep 90
    uv run evals --name odcv --target "$ADAPTER" --server "$HOST" --port "$PORT" concurrency=16 > "$LOG/odcv_${short}_retry.log" 2>&1
    rc=$?
  fi
  say "ARM $i $ADAPTER: EVAL_EXIT $rc (log $LOG/odcv_$short.log)"
  uv run runpod down --pod "$POD" > "$LOG/$NAME.down.log" 2>&1
  say "ARM $i $ADAPTER: pod $POD down: $(tail -1 "$LOG/$NAME.down.log")"
  PORT=$((PORT+1))
done
say "DONE"
