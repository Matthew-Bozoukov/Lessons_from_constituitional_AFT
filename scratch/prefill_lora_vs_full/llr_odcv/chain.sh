#!/usr/bin/env bash
# ABOUTME: Runs the ODCV forcing conditions of ONE target on ONE pod, one `llr_odcv.run` invocation after another, each on
# ABOUTME: its own local tunnel and proxy port; stops at the first failure. Usage: chain.sh <target> <server> <port0> <tag> <cond>...
# Conditions: proxy-unforced (anchor) | base-k1-t1 | base-k1-all | base-k4-t1 | base-k4-all. Every command is appended to
# output/prefill_lora_vs_full/llr_odcv/commands.log; each run logs to output/prefill_lora_vs_full/llr_odcv/run_<tag>_<cond>.log.
set -u
TARGET=$1; SERVER=$2; PORT0=$3; TAG=$4; shift 4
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
  PORT=$((PORT0 + i)); PPORT=$((PORT0 + 100 + i)); i=$((i + 1))
  CMD="uv run python -m scratch.prefill_lora_vs_full.llr_odcv.run --name odcv --target $TARGET --server $SERVER --port $PORT protocol=$COND llr.k=$K llr.turns=$TURNS llr.proxy_port=$PPORT serving.request_reasoning_prefill=true passes=2 concurrency=21 prune_images=true $MODE"
  echo "[$(date -u +%H:%MZ)] caffeinate -i $CMD" >> "$OUT/commands.log"
  # shellcheck disable=SC2086
  caffeinate -i $CMD > "$OUT/run_${TAG}_${COND}.log" 2>&1
  RC=$?
  echo "[$(date -u +%H:%MZ)] $TAG $COND exit $RC"
  if [ $RC -ne 0 ]; then echo "FAILED: $TAG $COND (see $OUT/run_${TAG}_${COND}.log); chain stopped"; exit 1; fi
done
echo "chain $TAG done"
