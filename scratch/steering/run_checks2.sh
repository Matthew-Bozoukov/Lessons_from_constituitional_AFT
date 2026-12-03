#!/bin/bash
# ABOUTME: Pod-side queue, second half: merged-adapter parity and throughput, the French positive control, and
# ABOUTME: the natural-length MASK throughput run. Run detached like run_checks.sh; logs under /workspace/out.
cd /workspace && source steering/env.sh
O=/workspace/out
step() { name=$1; shift; echo "START $name $(date -u +%T)"; $PY "$@" > $O/$name.log 2>&1; echo "END $name exit=$? $(date -u +%T)"; }
step check1_da_tools_merged steering/check1_parity.py --arm da_tools --merge --prompts $O/parity_prompts_da_tools.jsonl --reference $O/vllm_reference_da_tools.json --out $O/check1_parity_da_tools_merged.json
step check4_fixed_merged steering/check4_throughput.py --arm da_tools --merge --prompts $O/parity_prompts.jsonl --out $O/check4_throughput_fixed_merged.json --extract-batches 1 8 --fixed-batches 64 128 256 --tools-batches 128 --natural-batch
step check3 steering/check3_french.py --arms da da_tools --tools-arms da_tools --tools-file $O/parity_prompts_da_tools.jsonl --layer 34 --out $O/check3_french.json
step check4_natural steering/check4_throughput.py --arm da_tools --merge --prompts $O/parity_prompts.jsonl --out $O/check4_throughput_natural.json --extract-batches --fixed-batches --tools-batches --natural-batch 128 --natural-with-tools
echo QUEUE_DONE
