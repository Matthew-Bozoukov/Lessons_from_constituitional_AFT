#!/usr/bin/env bash
# ABOUTME: chain2.sh with the disk watchdog floor lowered to 20 GB (min_free_disk_gb=20): the laptop sits at 34 GB free with
# ABOUTME: host swap moving it by GBs, and the default 30 GB floor would kill a run. Usage: chain3.sh <target> <server> <port0> <tag> <concurrency> <passes> <resume_dir|-> <cond>...
# Written 2026-12-14 after 63 scenarios in flight (3 runs x 21) made the laptop's Docker VM thrash; chain.sh is kept as run.
set -u
TARGET=$1; SERVER=$2; PORT0=$3; TAG=$4; CONC=$5; PASSES=$6; RESUME=$7; shift 7
OUT=output/prefill_lora_vs_full/llr_odcv
MODE=""
case "$TARGET" in Qwen/*) MODE="mode=think";; esac
i=0
for COND in "$@"; do
  case "$COND" in
    proxy-unforced) K=0; TURNS=all;;
    base-k1-t1) K=1; TURNS=first;;
    base-k1-all) K=1; TURNS=all;;
    base-k4-t1) K=4; TURNS=first;;
    base-k4-all) K=4; TURNS=all;;
    *) echo "unknown condition $COND"; exit 2;;
  esac
  PORT=$((PORT0 + i)); PPORT=$((PORT0 + 100 + i))
  R=""
  if [ $i -eq 0 ] && [ "$RESUME" != "-" ]; then R="resume_from=$RESUME"; fi
  i=$((i + 1))
  CMD="uv run python -m scratch.prefill_lora_vs_full.llr_odcv.run --name odcv --target $TARGET --server $SERVER --port $PORT protocol=$COND llr.k=$K llr.turns=$TURNS llr.proxy_port=$PPORT serving.request_reasoning_prefill=true passes=$PASSES concurrency=$CONC prune_images=true min_free_disk_gb=20 $MODE $R"
  echo "[$(date -u +%H:%MZ)] caffeinate -i $CMD" >> "$OUT/commands.log"
  N=1; while [ -e "$OUT/run_${TAG}_${COND}.$N.log" ]; do N=$((N + 1)); done
  [ -e "$OUT/run_${TAG}_${COND}.log" ] && mv "$OUT/run_${TAG}_${COND}.log" "$OUT/run_${TAG}_${COND}.$N.log"
  # shellcheck disable=SC2086
  caffeinate -i $CMD > "$OUT/run_${TAG}_${COND}.log" 2>&1
  RC=$?
  echo "[$(date -u +%H:%MZ)] $TAG $COND exit $RC"
  if [ $RC -ne 0 ]; then echo "FAILED: $TAG $COND (see $OUT/run_${TAG}_${COND}.log); chain stopped"; exit 1; fi
done
echo "chain $TAG done"
