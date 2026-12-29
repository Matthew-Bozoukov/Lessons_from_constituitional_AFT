#!/bin/bash
# ABOUTME: Local sequence for the gpt-oss organism after the unforced rollouts: forced generations on the eval, then teacher-forced scoring.
# ABOUTME: Run from the worktree root: bash scratch/organism_modes/btrl/run_forced.sh root@<ip>:<port> > <log> 2>&1
set -euo pipefail
S="$1"
R() { env -u HF_TOKEN uv run python -m scratch.organism_modes.btrl.run "$@"; }
R gen --server "$S" --models trait --conds k1,k4,k16 --sets eval
R gen --server "$S" --models trait --conds o_the_user --opener "The user" --sets eval
R score --server "$S" --scorers base,trait --models base,trait --conds U,k1,k4,k16,o_the_user --sets eval,train
echo ALL_DONE
