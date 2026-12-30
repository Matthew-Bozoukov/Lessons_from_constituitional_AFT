#!/usr/bin/env bash
# ABOUTME: Runs the whole Qwen3.8-27B training check on a train pod, one measurement after another, each to its own log.
# ABOUTME: Run from the repo root on the pod: HF_HOME=/workspace/hf bash scratch/qwen38_train_check/run_all.sh  (VARIANTS="..." STEPS=10 to narrow)
set -u
LOG=/workspace/qwen38_check
mkdir -p "$LOG"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="${HF_HOME:-/workspace/hf}"
# The pod's own interpreter, not `uv run`: nothing may re-sync the environment the boot built
# (the `train` extra's causal-conv1d kernel is in it).
PY=.venv/bin/python
run() {  # name, then the check's arguments
  local name="$1"; shift
  echo "=== $(date -u +%H:%M:%S) START $name"
  "$PY" -m scratch.qwen38_train_check.check "$@" >"$LOG/$name.log" 2>&1
  echo "=== $(date -u +%H:%M:%S) END $name (exit $?)"
}
if [ "${EQUALITY:-1}" = "1" ]; then run equality equality; fi
for v in ${VARIANTS:-padded_sdpa padded_fa3 packed_fa3 packed_sdpa}; do
  run "train_$v" train --variant "$v" --steps "${STEPS:-10}"
done
echo "=== $(date -u +%H:%M:%S) ALL_DONE"
