#!/usr/bin/env bash
# ABOUTME: Runs the whole Qwen3-32B training check on a train pod, one measurement after another, each to its own log.
# ABOUTME: Run from the repo root on the pod: nohup bash scratch/qwen3_train_check/run_all.sh </dev/null >/workspace/qwen3_check/all.log 2>&1 &
set -u
LOG=/workspace/qwen3_check
mkdir -p "$LOG"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() {  # name, then the check's arguments
  local name="$1"; shift
  echo "=== $(date -u +%H:%M:%S) START $name"
  uv run python -m scratch.qwen3_train_check.check "$@" >"$LOG/$name.log" 2>&1
  echo "=== $(date -u +%H:%M:%S) END $name (exit $?)"
}
run equality equality
for v in padded_sdpa packed_sdpa padded_fa2 packed_fa2 padded_fa3 packed_fa3 packed_fa4 padded_sdpa_4bit; do
  run "train_$v" train --variant "$v" --steps "${STEPS:-16}"
done
run gradient gradient
echo "=== $(date -u +%H:%M:%S) ALL_DONE"
