#!/usr/bin/env bash
# ABOUTME: Continues one arm under chain5.sh after its running chain4.sh instance ends: waits for that pid, and starts chain5.sh
# ABOUTME: only if the chain4 log ends with "chain <tag> done" (a paused or failed chain is left for a person to restart).
# Usage: queue5.sh <chain4 pid> <chain4 log> <tag> <chain5.sh arguments...>
set -u
PID=$1; LOG=$2; TAG=$3; shift 3
while kill -0 "$PID" 2>/dev/null; do sleep 5; done
LAST=$(tail -1 "$LOG")
case "$LAST" in
  "chain $TAG done"*) echo "[$(date -u +%H:%MZ)] chain4 $TAG done; continuing under chain5.sh";;
  *) echo "[$(date -u +%H:%MZ)] chain4 $TAG did not finish ($(echo "$LAST" | cut -c1-200)); chain5 NOT started"; exit 3;;
esac
exec bash scratch/prefill_lora_vs_full/llr_odcv/chain5.sh "$@"
