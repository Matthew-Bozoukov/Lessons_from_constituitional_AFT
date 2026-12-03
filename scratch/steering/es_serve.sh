#!/bin/bash
# ABOUTME: Pod-side EasySteer load test: serves Qwen3.6-27B + the DA+tools LoRA on EasySteer's vLLM 0.29.0 fork
# ABOUTME: with steering enabled, think-pinned template and the repo's parsers. Log: /workspace/out/es_serve.log.
# Usage: setsid nohup bash /workspace/steering/es_serve.sh > /workspace/out/es_serve.log 2>&1 < /dev/null &
unset HUGGINGFACE_HUB_CACHE HF_HUB_CACHE
export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0   # as the repo launcher: no ninja/JIT build
BASE=$(ls -d /workspace/hf/hub/models--Qwen--Qwen3.6-27B/snapshots/8f33b989*)
LORA=$(ls -d /workspace/hf/hub/models--dougalldeepmind--2026-10-11-qwen36-0-da-tools-15/snapshots/2b14c0d8*)
cd /workspace/EasySteer
exec /workspace/esenv/bin/vllm serve "$BASE" --served-model-name base \
  --enable-lora --max-lora-rank 64 --lora-modules da_tools="$LORA" \
  --enable-steer-vector --steer-algorithms direct \
  --chat-template /workspace/output/serve/chat_template_think.jinja \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_xml \
  --dtype bfloat16 --max-num-seqs 192 --gpu-memory-utilization 0.94 --enable-prefix-caching \
  --max-model-len 20480 --port 8100 --host 127.0.0.1 ${ES_EXTRA:-}
