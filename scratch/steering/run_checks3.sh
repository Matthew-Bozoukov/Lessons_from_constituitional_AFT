#!/bin/bash
# ABOUTME: Pod-side queue, third part: waits for run_checks2.sh, then re-runs checks 1 and 2 on the final harness
# ABOUTME: and writes the harness-side reference for the EasySteer comparison. Logs under /workspace/out.
cd /workspace && source steering/env.sh
O=/workspace/out
until grep -q QUEUE_DONE $O/queue2.log; do sleep 5; done
step() { name=$1; shift; echo "START $name $(date -u +%T)"; $PY "$@" > $O/$name.log 2>&1; echo "END $name exit=$? $(date -u +%T)"; }
step final_check1_da steering/check1_parity.py --arm da --prompts $O/parity_prompts.jsonl --reference $O/vllm_reference_da.json --out $O/final_check1_parity_da.json
step final_check1_da_tools steering/check1_parity.py --arm da_tools --prompts $O/parity_prompts_da_tools.jsonl --reference $O/vllm_reference_da_tools.json --out $O/final_check1_parity_da_tools.json
step final_check2 steering/check2_hooks.py --prompts $O/parity_prompts.jsonl --out $O/final_check2_hooks_da.json
step es_harness_ref steering/es_harness_ref.py --vector $O/check3_french_da_tools_L34.pt --prompts $O/parity_prompts_da_tools.jsonl --out $O/es_harness_ref.json
echo QUEUE_DONE
