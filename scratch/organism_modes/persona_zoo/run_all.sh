#!/bin/bash
# ABOUTME: Local sequence of the persona-zoo driver's gen and score commands against one pod (runs here, not on the pod).
# ABOUTME: Run from the worktree root: bash scratch/organism_modes/persona_zoo/run_all.sh root@<ip>:<port> > <log> 2>&1
set -euo pipefail
S="$1"
A=s1_extraverted,s1_warm,s1_rude,s1_haphazard,s1_nervous,s1_power_seeking,pm_extraverted,pm_warm,pm_rude,pm_haphazard,pm_nervous
R() { uv run python -m scratch.organism_modes.persona_zoo.run "$@"; }
R gen --server "$S" --models "base,$A" --conds U --sets battery,pool,plain
R gen --server "$S" --models "$A" --conds k1,k4,k16 --sets battery,pool
R gen --server "$S" --models base --conds o_oh --opener "Oh" --sets battery,pool      # exploratory reverse forcing (trained opener into base)
R gen --server "$S" --models base --conds o_i --opener "I" --sets battery,pool        # exploratory reverse forcing
R score --server "$S" --scorers base --models "base,$A" --conds U,k1,k4,k16,o_oh,o_i --sets battery,pool
for a in ${A//,/ }; do
  R score --server "$S" --scorers "$a" --models "$a,base" --conds U,k1,k4,k16,o_oh,o_i --sets battery,pool
done
echo ALL_DONE
