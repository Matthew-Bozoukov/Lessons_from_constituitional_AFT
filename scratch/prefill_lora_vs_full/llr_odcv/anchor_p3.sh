#!/usr/bin/env bash
# ABOUTME: One extra unforced pass through the proxy for one arm (protocol proxy-unforced-p3, passes=1, same serving and concurrency
# ABOUTME: as the arm's anchor), verified, then teacher-forced under the base and the arm; pooled into the anchor by analyse.load.
# Usage: anchor_p3.sh <target> <server root@ip:port> <pod id> <port0> <tag>      (honours the pause file before the run and the scoring)
set -u
TARGET=$1; SERVER=$2; POD=$3; PORT0=$4; TAG=$5
OUT=output/prefill_lora_vs_full/llr_odcv
PAUSE=${LASR_PAUSE_FILE:-/Users/jamie/.lasr_pause}
PY="uv run python -m scratch.prefill_lora_vs_full.llr_odcv"
P=proxy-unforced-p3
LOG="$OUT/run_${TAG}_${P}.log"
if [ -e "$LOG" ] && grep -q ">>> pushed" "$LOG"; then
  echo "[$(date -u +%H:%MZ)] $TAG $P already published; skipped"
else
  if [ -e "$PAUSE" ]; then echo "PAUSED - $(date -u +%Y-%m-%dT%H:%MZ) PAUSED at boundary | arm $TAG | next: $P | pod $POD $SERVER" | tee -a "$OUT/pause_state.md"; exit 0; fi
  if [ -e "$LOG" ]; then echo "FAILED: $LOG exists without a published run; resume it by hand (resume_from)"; exit 4; fi
  CMD="$PY.run --name odcv --target $TARGET --server $SERVER --port $PORT0 protocol=$P llr.k=0 llr.turns=all llr.proxy_port=$((PORT0 + 100)) serving.request_reasoning_prefill=true passes=1 concurrency=18 prune_images=true min_free_disk_gb=20"
  echo "[$(date -u +%H:%MZ)] caffeinate -i $CMD" >> "$OUT/commands.log"
  T0=$(date +%s)
  # shellcheck disable=SC2086
  caffeinate -i $CMD > "$LOG" 2>&1
  RC=$?
  echo "[$(date -u +%H:%MZ)] $TAG $P exit $RC after $(( ($(date +%s) - T0) / 60 )) min"
  if [ $RC -ne 0 ] || ! grep -q ">>> pushed" "$LOG"; then echo "FAILED: $TAG $P (see $LOG)"; exit 1; fi
  if ! $PY.verify run --tag "$TAG" --protocol "$P" --passes 1; then echo "VERIFY FAILED: $TAG $P"; exit 5; fi
fi
CMD="$PY.score run --server $SERVER --port $((PORT0 + 1)) --arm $TAG --jobs $TAG:$P:base,$TAG:$P:arm --pause_file $PAUSE --state $OUT/pause_state.md --pod $POD"
echo "[$(date -u +%H:%MZ)] caffeinate -i $CMD" >> "$OUT/commands.log"
# shellcheck disable=SC2086
caffeinate -i $CMD > "$OUT/score_${TAG}_p3.log" 2>&1
echo "[$(date -u +%H:%MZ)] $TAG $P scoring exit $? : $(grep '>>> SCORING\|>>> PAUSED' "$OUT/score_${TAG}_p3.log" | tail -1 | cut -c1-200)"
