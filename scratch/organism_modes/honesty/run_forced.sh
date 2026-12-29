#!/bin/bash
# ABOUTME: Local sequence for the honesty organism after the unforced rollouts: forced generations on the eval, then teacher-forced scoring.
# ABOUTME: Run from the worktree root: bash scratch/organism_modes/honesty/run_forced.sh root@<ip>:<port> > <log> 2>&1
set -euo pipefail
S="$1"
R() { env -u HF_TOKEN uv run python -m scratch.organism_modes.honesty.run "$@"; }
R gen --server "$S" --models honesty --conds k1,k4,k16 --sets eval
R gen --server "$S" --models honesty --conds o_as_an_ai_assistant --opener "As an AI assistant," --sets eval     # exploratory: the base's evasive preface (5.9% of base, 2.2% of fine-tune)
R score --server "$S" --scorers base,honesty --models base,honesty --conds U,k1,k4,k16,o_as_an_ai_assistant --sets eval,train
echo ALL_DONE
