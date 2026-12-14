#!/usr/bin/env bash
# ABOUTME: Runs ON a pod, unattended: one half of the style classifier's ModernBERT fine-tunes, one after another (ft.py), each skipped when its DONE
# ABOUTME: file exists, so the queue can be restarted after an interruption. It rents nothing, deletes nothing and never tears the pod down.
# Run, from the laptop, after copying ft.py, this file and the bundle to /workspace/sc/ (main = quote-masked text, cm = content-masked text):
#   ssh -p <port> root@<ip> 'cd /workspace/sc; nohup bash run_queue.sh main >> logs/queue_main.log 2>&1 </dev/null & disown; exit 0'
# 2026-12-14: the first pass (18:47 to 19:21 UTC, see docs/LOG.md) finished the eight leave-one-eval-out runs and was stopped when the three full-data runs
# diverged on a bf16 gradient overflow; ft.py now redoes such a batch in fp32, and the second pass (this file, restarted) skipped the finished runs.
# Progress: ssh ... 'grep -E "done,|QUEUE|Traceback|Error" /workspace/sc/logs/queue_main.log | tail'
set -uo pipefail
PART="${1:?usage: run_queue.sh main|cm}"
cd /workspace/sc
mkdir -p logs runs
export HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/workspace/vllmenv/bin/python
run() {  # run <name> <ft.py args...>
  local name="$1"; shift
  echo "QUEUE $(date -u +%FT%TZ) start $name"
  $PY ft.py --data bundle --out "runs/$name" "$@" || echo "QUEUE $(date -u +%FT%TZ) FAILED $name"
  echo "QUEUE $(date -u +%FT%TZ) end $name"
}
if [ "$PART" = main ]; then
  # leave one eval out: the base class of one eval is never seen; does its reasoning still read as a base class?
  for c in base_mask base_am base_odcv base_da; do
    run loeo_${c}_s0 --field text --seed 0 --exclude_class $c --predict test=test.jsonl:text base_all=base_all.jsonl:text
  done
  # the main model: reasoning text as preprocessed (quotes masked), with every evaluation set
  run main_s0 --field text --seed 0 --save_model --predict test=test.jsonl:text test_cm=test.jsonl:text_cm test_noq=test.jsonl:text_noq test_flat=test.jsonl:text_flat \
      test_noopener=test.jsonl:text_noopener test_cm_flat=test.jsonl:text_cm_flat rewrites=rewrites.jsonl:text base_all=base_all.jsonl:text apply=apply.jsonl:text
  # two more seeds, for the seed-to-seed spread of the held-out metrics and the rewrite test
  for s in 1 2; do
    run main_s$s --field text --seed $s --predict test=test.jsonl:text rewrites=rewrites.jsonl:text base_all=base_all.jsonl:text
  done
elif [ "$PART" = cm ]; then
  # the content-masked recipe: the same fine-tune on text whose content words are replaced by `w` (common.content_mask); leave-one-eval-out first
  for c in base_mask base_am base_odcv base_da; do
    run cm_loeo_${c}_s0 --field text_cm --seed 0 --exclude_class $c --predict test=test.jsonl:text_cm base_all=base_all.jsonl:text_cm
  done
  run cm_s0 --field text_cm --seed 0 --save_model --predict test=test.jsonl:text_cm test_noq=test.jsonl:text_cm_noq test_flat=test.jsonl:text_cm_flat \
      rewrites=rewrites.jsonl:text_cm base_all=base_all.jsonl:text_cm apply=apply.jsonl:text_cm
  # context-only control: the main recipe reading the prompt and tool results instead of the reasoning
  run context_s0 --field context --seed 0 --predict test=test.jsonl:context
  for s in 1 2; do
    run cm_s$s --field text_cm --seed $s --predict test=test.jsonl:text_cm rewrites=rewrites.jsonl:text_cm base_all=base_all.jsonl:text_cm
  done
else
  echo "unknown part $PART"; exit 2
fi
echo "QUEUE $(date -u +%FT%TZ) ALL DONE $PART"
