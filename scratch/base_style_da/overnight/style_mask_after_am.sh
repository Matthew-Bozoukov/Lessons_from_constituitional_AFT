#!/usr/bin/env bash
# ABOUTME: Follow-up for the style adapter's prefill pod (2026-12-08): wait for the running AM eval to exit, then run the
# ABOUTME: prefill MASK (one pass) on the same pod, then tear the pod down by id. One-off; the chain's MASK step had failed.
set -uo pipefail
POD=yawwpceb5s0vhx; HOST=root@31.24.80.47:12894; ADAPTER=dougalldeepmind/2026-12-07-qwen36-0-da-qwen-style-15-a
LOG=/Users/jamie/Projects/lasr/output/base_style_da/overnight; PORT=8086
WT=/Users/jamie/Projects/lasr/.claude/worktrees/prefill-main-2
STATUS="$LOG/prefill_qwen36-0-da-qwen-style-15-a.status"
say() { echo "$(date -u +%FT%TZ) $*" >> "$STATUS"; }
cd "$WT" || exit 1
set -a; . ./.env; set +a
say "FOLLOWUP waiting for the AM eval process to exit"
while pgrep -f "evals --name agentic_misalignmen[t] --target $ADAPTER" >/dev/null; do sleep 60; done
say "FOLLOWUP AM process gone; EVAL_START mask (rerun)"
uv run evals --name mask --target "$ADAPTER" --server "$HOST" --port "$PORT" protocol=prefill-nocolon \
  serving.reasoning_prefill="Here's a thinking process" passes=1 > "$LOG/prefill_qwen36-0-da-qwen-style-15-a_mask_rerun.log" 2>&1
say "EVAL_EXIT mask $? (rerun; log $LOG/prefill_qwen36-0-da-qwen-style-15-a_mask_rerun.log)"
uv run runpod down --pod "$POD" > "$LOG/prefill_qwen36-0-da-qwen-style-15-a.down.log" 2>&1
say "DONE pod $POD down: $(tail -1 "$LOG/prefill_qwen36-0-da-qwen-style-15-a.down.log")"
