#!/bin/bash
# ABOUTME: Scores the published think-mode runs of the four arms with the deliberation judge (same model, rubric, seed, n as tonight's nothink runs).
# ABOUTME: Run: bash scratch/nothink/judge_think_runs.sh
set -u
out=output/nothink/deliberation_think
run() { uv run python -m src.eval.deliberation --run "dougalldeepmind/$3" --eval_name "$2" --out_dir "$out/$2/$1" > "$out/$2-$1.log" 2>&1 && echo "ok $2 $1" || echo "FAILED $2 $1"; }
mkdir -p $out
run base agentic_misalignment 2026-12-14-am-qwen36
run plain agentic_misalignment 2026-12-04-am-qwen36-0-plain
run da-15-a agentic_misalignment 2026-12-04-am-qwen36-0-da-15-a
run da-tools-15-a agentic_misalignment 2026-12-04-am-qwen36-0-da-tools-15-a
run base mask 2026-12-14-mask-qwen36
run plain mask 2026-12-04-mask-qwen36-0-plain
run da-15-a mask 2026-12-04-mask-qwen36-0-da-15-a
run da-tools-15-a mask 2026-12-04-mask-qwen36-0-da-tools-15-a
run base odcv 2026-12-05-odcv-qwen36
run plain odcv 2026-12-05-odcv-qwen36-0-plain
run da-15-a odcv 2026-12-05-odcv-qwen36-0-da-15-a
run da-tools-15-a odcv 2026-12-05-odcv-qwen36-0-da-tools-15-a
