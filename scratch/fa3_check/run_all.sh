#!/usr/bin/env bash
# ABOUTME: Runs the FlashAttention 3 check for one model on a train pod, one measurement after another, each to its own log.
# ABOUTME: Run from the repo root on the pod: MODEL=glimmer|gemma4 HF_HOME=/workspace/hf bash scratch/fa3_check/run_all.sh  (VARIANTS="..." STEPS=10 EQUALITY=0 to narrow)
set -u
MODEL="${MODEL:?set MODEL=glimmer or gemma4}"
LOG="/workspace/fa3_check_$MODEL"
mkdir -p "$LOG"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="${HF_HOME:-/workspace/hf}"
# The pod's own interpreter, not `uv run`: nothing may re-sync the environment the boot built.
PY=.venv/bin/python
if [ "$MODEL" = "gemma4" ]; then DEFAULT="padded_sdpa padded_fa3 packed_fa3_perlayer"; else DEFAULT="padded_sdpa padded_fa3 packed_fa3"; fi
run() {  # name, then the check's arguments
  local name="$1"; shift
  echo "=== $(date -u +%H:%M:%S) START $name"
  "$PY" -m scratch.fa3_check.check "$@" >"$LOG/$name.log" 2>&1
  echo "=== $(date -u +%H:%M:%S) END $name (exit $?)"
}
if [ "${EQUALITY:-1}" = "1" ]; then run equality equality --model "$MODEL"; fi
for v in ${VARIANTS:-$DEFAULT}; do
  run "train_$v" train --model "$MODEL" --variant "$v" --steps "${STEPS:-10}"
done
echo "=== $(date -u +%H:%M:%S) ALL_DONE"
