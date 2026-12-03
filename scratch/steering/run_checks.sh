#!/bin/bash
# ABOUTME: Pod-side queue: runs the steering checks back to back so the GPU never idles between them.
# ABOUTME: Run detached: setsid nohup bash /workspace/steering/run_checks.sh > /workspace/out/queue.log 2>&1 </dev/null &
# Needs /workspace/out/vllm_reference_{da,da_tools}.json (scratch/steering/vllm_reference.py, driver side) and
# no vLLM server on the GPU. Each step logs to /workspace/out/<step>.log; the queue log gets one line per step.
cd /workspace && source steering/env.sh
O=/workspace/out
step() { name=$1; shift; echo "START $name $(date -u +%T)"; $PY "$@" > $O/$name.log 2>&1; echo "END $name exit=$? $(date -u +%T)"; }
step check1_da steering/check1_parity.py --arm da --prompts $O/parity_prompts.jsonl --reference $O/vllm_reference_da.json --out $O/check1_parity_da.json
step check1_da_tools steering/check1_parity.py --arm da_tools --prompts $O/parity_prompts_da_tools.jsonl --reference $O/vllm_reference_da_tools.json --out $O/check1_parity_da_tools.json
step check4_fixed steering/check4_throughput.py --arm da_tools --prompts $O/parity_prompts.jsonl --out $O/check4_throughput_fixed.json --natural-batch
step check3 steering/check3_french.py --arms da da_tools --tools-arms da_tools --tools-file $O/parity_prompts_da_tools.jsonl --layer 34 --out $O/check3_french.json
step check4_natural steering/check4_throughput.py --arm da_tools --prompts $O/parity_prompts.jsonl --out $O/check4_throughput_natural.json --extract-batches --fixed-batches --tools-batches --natural-batch 64 --natural-with-tools
echo QUEUE_DONE
