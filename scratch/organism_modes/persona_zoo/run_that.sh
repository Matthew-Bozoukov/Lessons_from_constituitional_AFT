#!/bin/bash
# ABOUTME: Adds the fixed base opener "That" (50.6% of our base pool responses) to every zoo adapter, then teacher-forces those rollouts.
# ABOUTME: Run from the worktree root after run_all.sh: bash scratch/organism_modes/persona_zoo/run_that.sh root@<ip>:<port> > <log> 2>&1
set -euo pipefail
S="$1"
A=s1_extraverted,s1_warm,s1_rude,s1_haphazard,s1_nervous,s1_power_seeking,pm_extraverted,pm_warm,pm_rude,pm_haphazard,pm_nervous
R() { uv run python -m scratch.organism_modes.persona_zoo.run "$@"; }
R gen --server "$S" --models "$A" --conds o_that --opener "That" --sets battery,pool
R score --server "$S" --scorers base --models "$A" --conds o_that --sets battery,pool
for a in ${A//,/ }; do
  R score --server "$S" --scorers "$a" --models "$a" --conds o_that --sets battery,pool
done
echo ALL_DONE
