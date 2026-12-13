#!/usr/bin/env bash
# ABOUTME: Runs da_prompt_rollouts.py generate once per target, each on its own local tunnel port (back-to-back runs on one
# ABOUTME: port collide, docs/GOTCHAS.md 2026-11-03). Usage: <user@host:port> <condition> <first local port> [targets...]
set -u
SERVER=$1; COND=$2; PORT=$3; shift 3
TARGETS=${*:-base lora_da lora_control full_da full_control}
for t in $TARGETS; do
  uv run python -m scratch.prefill_lora_vs_full.da_prompt_rollouts generate --server "$SERVER" --port "$PORT" --condition "$COND" --targets "$t"
  PORT=$((PORT + 1))
done
