#!/usr/bin/env bash
# ABOUTME: Unattended prefill evals for one adapter on one serving pod: MASK (one pass, as the 2026-12-01 prefill runs) then
# ABOUTME: Agentic Misalignment, each with serving.reasoning_prefill="Here's a thinking process" (protocol=prefill-nocolon), then teardown.
# Run (detached):
#   nohup bash scratch/base_style_da/overnight/prefill_chain.sh <pod> root@<ip>:<port> <org>/<adapter> <logdir> <tunnel port> \
#       > <logdir>/prefill_<short>.driver.log 2>&1 </dev/null &
# Drives from the worktree that carries serving.reasoning_prefill (main + 799e661a); the pod is torn down by id after both evals.
set -uo pipefail
POD="${1:?pod}"; HOST="${2:?root@ip:port}"; ADAPTER="${3:?org/adapter}"; LOG="${4:?logdir}"; PORT="${5:?tunnel port}"
WT=/Users/jamie/Projects/lasr/.claude/worktrees/prefill-main-2
short=$(basename "$ADAPTER" | sed 's/^[0-9-]*//')
STATUS="$LOG/prefill_$short.status"
say() { echo "$(date -u +%FT%TZ) $*" >> "$STATUS"; }
cd "$WT" || exit 1
set -a; . ./.env; set +a
while lsof -nP -iTCP:$PORT -sTCP:LISTEN >/dev/null 2>&1; do PORT=$((PORT+1)); done
say "START pod $POD host $HOST adapter $ADAPTER port $PORT commit $(git rev-parse --short HEAD)"
# sshd on the pod can come up after the launcher's READY (2026-12-08: a chain tore a fresh pod down on a refused
# connection); wait for it, up to 20 minutes, before the first eval. Never tear down on a preflight failure.
IP=${HOST#root@}; IP=${IP%%:*}; SPORT=${HOST##*:}
ok=0
for i in $(seq 1 40); do
  if ssh -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=20 -p "$SPORT" "root@$IP" 'echo SSH_OK' 2>/dev/null | grep -q SSH_OK; then ok=1; break; fi
  sleep 30
done
if [ "$ok" != 1 ]; then say "DONE SSH_UNREACHABLE after 20 min; pod $POD LEFT UP for diagnosis (uv run runpod down --pod $POD when done)"; exit 2; fi
say "SSH reachable after $((i * 30))s"
for ev in mask agentic_misalignment; do
  extra=""; [ "$ev" = mask ] && extra="passes=1"
  say "EVAL_START $ev"
  uv run evals --name "$ev" --target "$ADAPTER" --server "$HOST" --port "$PORT" protocol=prefill-nocolon \
    serving.reasoning_prefill="Here's a thinking process" $extra > "$LOG/prefill_${short}_$ev.log" 2>&1
  say "EVAL_EXIT $ev $? (log $LOG/prefill_${short}_$ev.log)"
done
uv run runpod down --pod "$POD" > "$LOG/prefill_$short.down.log" 2>&1
say "DONE pod $POD down: $(tail -1 "$LOG/prefill_$short.down.log")"
