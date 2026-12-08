#!/usr/bin/env bash
# ABOUTME: Rents a serving pod for one adapter's prefill evals (retrying "no instances" every 5 min, on the replacement image,
# ABOUTME: from the prefill worktree so the bootstrap matches the driver), then hands it to prefill_chain.sh.
# Run (detached):
#   nohup bash scratch/base_style_da/overnight/prefill_arm.sh <name> <org>/<adapter> <logdir> <tunnel port> \
#       > <logdir>/prefill_arm_<name>.driver.log 2>&1 </dev/null &
set -uo pipefail
NAME="${1:?name}"; ADAPTER="${2:?org/adapter}"; LOG="${3:?logdir}"; PORT="${4:?tunnel port}"
WT=/Users/jamie/Projects/lasr/.claude/worktrees/prefill-main-2
IMAGE=runpod/pytorch:1.6.0-cu1281-torch271-ubuntu2204
DC=EU-FR-1,US-NC-1,EU-SE-1,EU-NL-1,EU-CZ-1,EU-RO-1,US-TX-3,US-KS-2,US-GA-2,CA-MTL-3
STATUS="$LOG/prefill_arm_$NAME.status"
say() { echo "$(date -u +%FT%TZ) $*" >> "$STATUS"; }
cd "$WT" || exit 1
set -a; . ./.env; set +a
placed=0
for try in $(seq 1 36); do                       # up to 3 h of "no instances"
  uv run runpod up "$NAME" --eval mask --target "$ADAPTER" --max_hours 5 --image "$IMAGE" --data_centers "$DC" > "$LOG/$NAME.up.log" 2>&1 && { placed=1; break; }
  if grep -q "no longer any instances" "$LOG/$NAME.up.log"; then say "no instances (try $try), retrying in 300s"; sleep 300; continue; fi
  say "DONE LAUNCH_FAILED (not capacity): see $LOG/$NAME.up.log"; exit 2
done
[ "$placed" = 1 ] || { say "DONE LAUNCH_FAILED: no instances after 3h"; exit 2; }
POD=$(grep -E "^pod:" "$LOG/$NAME.up.log" | awk '{print $2}' | tail -1)
HOST=$(grep -E "^host:" "$LOG/$NAME.up.log" | awk '{print $2}' | tail -1)
[ -n "$POD" ] && [ -n "$HOST" ] || { say "DONE ABORT: could not parse pod/host (a pod may be up: $LOG/$NAME.up.log)"; exit 3; }
say "PLACED pod $POD host $HOST; handing to prefill_chain.sh"
bash "${CHAIN:-/Users/jamie/Projects/lasr/scratch/base_style_da/overnight/prefill_chain.sh}" "$POD" "$HOST" "$ADAPTER" "$LOG" "$PORT"
say "DONE chain exit $?"
