#!/bin/bash
# ABOUTME: Pod setup for the steering harness: the pinned base revision + three adapters into /workspace/hf,
# ABOUTME: and peft/accelerate/flash-linear-attention as an overlay beside (never inside) the vLLM venv.
# Run ON the pod (an `uv run runpod up --eval mask --target <adapter>` pod), after scp-ing scratch/steering/*
# to /workspace/steering:    nohup bash /workspace/steering/setup_pod.sh > /workspace/out/setup.log 2>&1 </dev/null &
#
# Why an overlay: the harness must run on the torch and transformers builds vLLM serves on, so it uses
# /workspace/vllmenv's interpreter untouched and adds the three packages vLLM does not ship via PYTHONPATH.
# Versions are the root uv.lock's (peft 0.20.0, accelerate 1.14.0, flash-linear-attention + fla-core 0.5.2).
# Why the explicit cache: the pod image exports HUGGINGFACE_HUB_CACHE=/runpod-volume/.cache/huggingface/hub to
# the boot script, so the boot's own pre-pull lands there (and at the repo HEAD, not the pinned revision),
# while everything started over SSH reads HF_HOME=/workspace/hf (docs/GOTCHAS.md 2026-12-02).
set -euo pipefail
mkdir -p /workspace/out /workspace/steer_extra
unset HUGGINGFACE_HUB_CACHE HF_HUB_CACHE
export HF_HOME=/workspace/hf
HF=/workspace/vllmenv/bin/hf
$HF download Qwen/Qwen3.6-27B --revision 8f33b98937c6031bb49e713dee3e8e185aafd26f >/dev/null
$HF download dougalldeepmind/2026-10-05-qwen36-0-da-15 --revision ce773a6b >/dev/null
$HF download dougalldeepmind/2026-10-05-qwen36-0-plain --revision 1565d4f3 >/dev/null
$HF download dougalldeepmind/2026-10-11-qwen36-0-da-tools-15 --revision 2b14c0d8 >/dev/null
(cd /workspace && uv pip install --no-config --no-deps --python /workspace/vllmenv/bin/python \
    --target /workspace/steer_extra peft==0.20.0 accelerate==1.14.0 flash-linear-attention==0.5.2 fla-core==0.5.2)
cat > /workspace/steering/env.sh <<'EOF'
# source this, then run:  $PY /workspace/steering/<script>.py ...
unset HUGGINGFACE_HUB_CACHE HF_HUB_CACHE
export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/workspace/steering:/workspace/steer_extra
export PY=/workspace/vllmenv/bin/python
EOF
echo SETUP_DONE
