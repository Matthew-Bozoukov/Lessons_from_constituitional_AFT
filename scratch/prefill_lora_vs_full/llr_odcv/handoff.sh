#!/usr/bin/env bash
# ABOUTME: Waits for ONE local eval driver (pid) to exit, checks its log shows the run was published, then continues that
# ABOUTME: pod's conditions with chain3.sh. Usage: handoff.sh <pid> <run log> <chain3.sh arguments...>
set -u
PID=$1; LOG=$2; shift 2
while kill -0 "$PID" 2>/dev/null; do sleep 5; done
if ! grep -q ">>> pushed" "$LOG"; then echo "FAILED: the run before the handoff did not publish ($LOG); chain stopped"; exit 1; fi
echo "[$(date -u +%H:%MZ)] handoff after $(basename "$LOG") exit 0"
exec bash scratch/prefill_lora_vs_full/llr_odcv/chain3.sh "$@"
