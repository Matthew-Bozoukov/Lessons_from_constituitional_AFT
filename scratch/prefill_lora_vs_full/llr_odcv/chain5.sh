#!/usr/bin/env bash
# ABOUTME: chain4.sh plus the k = 16 conditions (base-k16-all, base-k16-t1), added 2026-12-14 while chain4.sh instances were running.
# ABOUTME: One pod's serial chain with a safe pause between steps: generation runs, then scoring; skips published runs, resumes a cut-off one.
# Usage: chain5.sh <target> <server root@ip:port> <pod id> <port0> <tag> <concurrency> <passes> <step>...
#   step = proxy-unforced | base-k{1,4,16}-{t1,all} | score:<job>,<job>,...
# PAUSE: immediately before every step (and, inside the scoring driver, before every scoring job) the chain looks for
#   $LASR_PAUSE_FILE (default /Users/jamie/.lasr_pause). If it exists the chain starts nothing, appends one line to
#   output/prefill_lora_vs_full/llr_odcv/pause_state.md (arm, next step, steps finished, pod) and exits 0. No waiting loop.
# RESUME: run the same command again with a FRESH <port0> (a finished driver's tunnel can hold its port for a while):
#   published runs (their log has ">>> pushed") are skipped, a run that was cut off continues with resume_from=<its out_dir>.
# Never edit this file while an instance of it is running (bash reads scripts incrementally); write a new file.
set -u
TARGET=$1; SERVER=$2; POD=$3; PORT0=$4; TAG=$5; CONC=$6; PASSES=$7; shift 7
OUT=output/prefill_lora_vs_full/llr_odcv
PAUSE=${LASR_PAUSE_FILE:-/Users/jamie/.lasr_pause}
STATE=$OUT/pause_state.md
PY="uv run python -m scratch.prefill_lora_vs_full.llr_odcv"
MODE=""
case "$TARGET" in Qwen/*) MODE="mode=think";; esac
FINISHED=""
i=0
for STEP in "$@"; do
  PORT=$((PORT0 + i)); PPORT=$((PORT0 + 100 + i))
  i=$((i + 1))
  REST="${*:$i}"
  LOG="$OUT/run_${TAG}_${STEP}.log"
  case "$STEP" in
    score:*) KIND=score;;
    proxy-unforced) KIND=gen; K=0; TURNS=all;;
    base-k1-t1) KIND=gen; K=1; TURNS=first;;
    base-k1-all) KIND=gen; K=1; TURNS=all;;
    base-k4-t1) KIND=gen; K=4; TURNS=first;;
    base-k4-all) KIND=gen; K=4; TURNS=all;;
    base-k16-t1) KIND=gen; K=16; TURNS=first;;
    base-k16-all) KIND=gen; K=16; TURNS=all;;
    *) echo "unknown step $STEP"; exit 2;;
  esac
  if [ $KIND = gen ] && [ -e "$LOG" ] && grep -q ">>> pushed" "$LOG"; then
    echo "[$(date -u +%H:%MZ)] $TAG $STEP already published ($(grep -o '>>> pushed .*' "$LOG" | tail -1)); skipped"
    FINISHED="$FINISHED $STEP"
    continue
  fi
  if [ -e "$PAUSE" ]; then
    LINE="- $(date -u +%Y-%m-%dT%H:%MZ) PAUSED at boundary | arm $TAG | next: $STEP | finished:${FINISHED:- none} | left: $REST | pod $POD $SERVER"
    echo "$LINE" >> "$STATE"
    echo "PAUSED $LINE"
    exit 0
  fi
  if [ $KIND = score ]; then
    JOBS=${STEP#score:}
    N=1; while [ -e "$OUT/score_${TAG}.$N.log" ]; do N=$((N + 1)); done
    SLOG="$OUT/score_${TAG}.$N.log"
    CMD="$PY.score run --server $SERVER --port $PORT --arm $TAG --jobs $JOBS --pause_file $PAUSE --state $STATE --pod $POD"
    echo "[$(date -u +%H:%MZ)] caffeinate -i $CMD" >> "$OUT/commands.log"
    # shellcheck disable=SC2086
    caffeinate -i $CMD > "$SLOG" 2>&1
    RC=$?
    echo "[$(date -u +%H:%MZ)] $TAG scoring exit $RC ($SLOG)"
    if grep -q ">>> PAUSED" "$SLOG"; then echo "PAUSED inside scoring: $(grep '>>> PAUSED' "$SLOG" | tail -1)"; exit 0; fi
    if [ $RC -ne 0 ] || ! grep -q ">>> SCORING COMPLETE" "$SLOG"; then echo "FAILED: $TAG scoring (see $SLOG); chain stopped"; exit 1; fi
    FINISHED="$FINISHED score"
    continue
  fi
  R=""
  if [ -e "$LOG" ] || [ -e "$OUT/proxy" ]; then
    RD=$($PY.verify resume_dir --tag "$TAG" --protocol "$STEP" 2>/dev/null | tail -1)
    case "$RD" in
      -) ;;
      output/*) R="resume_from=$RD";;
      *) echo "FAILED: cannot tell which out_dir to resume for $TAG $STEP ('$RD'); chain stopped"; exit 4;;
    esac
  fi
  CMD="$PY.run --name odcv --target $TARGET --server $SERVER --port $PORT protocol=$STEP llr.k=$K llr.turns=$TURNS llr.proxy_port=$PPORT serving.request_reasoning_prefill=true passes=$PASSES concurrency=$CONC prune_images=true min_free_disk_gb=20 $MODE $R"
  echo "[$(date -u +%H:%MZ)] caffeinate -i $CMD" >> "$OUT/commands.log"
  N=1; while [ -e "$OUT/run_${TAG}_${STEP}.$N.log" ]; do N=$((N + 1)); done
  [ -e "$LOG" ] && mv "$LOG" "$OUT/run_${TAG}_${STEP}.$N.log"
  T0=$(date +%s)
  # shellcheck disable=SC2086
  caffeinate -i $CMD > "$LOG" 2>&1
  RC=$?
  echo "[$(date -u +%H:%MZ)] $TAG $STEP exit $RC after $(( ($(date +%s) - T0) / 60 )) min"
  if [ $RC -ne 0 ] || ! grep -q ">>> pushed" "$LOG"; then echo "FAILED: $TAG $STEP (see $LOG); chain stopped"; exit 1; fi
  if ! $PY.verify run --tag "$TAG" --protocol "$STEP" --passes "$PASSES"; then
    echo "VERIFY FAILED: $TAG $STEP is published but did not pass the rollout checks (see $OUT/verify.jsonl); chain stopped"; exit 5
  fi
  FINISHED="$FINISHED $STEP"
done
echo "chain $TAG done:$FINISHED"
