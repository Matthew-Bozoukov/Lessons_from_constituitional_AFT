#!/usr/bin/env bash
# ABOUTME: Rents ONE eval pod for a target via `uv run runpod up --eval mask`, trying cheap card types in order and moving on
# ABOUTME: only when RunPod answers "no longer any instances" (nothing was placed); any other failure stops. Usage: <name> <target> <log>
set -u
NAME=$1; TARGET=$2; LOG=$3
DCS=EU-FR-1,US-NC-1,EU-SE-1,EU-NL-1,EU-CZ-1,EU-RO-1,US-TX-3,US-KS-2,US-GA-2,CA-MTL-3,US-CA-2,US-IL-1,US-WA-1,EU-NO-1
# CARDS (env, comma separated) overrides the default cheap-card order, e.g. for Qwen3.6-27B:
#   CARDS="NVIDIA H200 NVL,NVIDIA H100 NVL,NVIDIA H200" bash scratch/prefill_lora_vs_full/rent_eval_pod.sh ...
CARDS=${CARDS:-"NVIDIA RTX 6000 Ada Generation,NVIDIA L40S,NVIDIA RTX A6000,NVIDIA A40,NVIDIA A100 80GB PCIe,NVIDIA A100-SXM4-80GB"}
HOURS=${HOURS:-5}
IFS=, read -r -a CARD_LIST <<< "$CARDS"
for g in "${CARD_LIST[@]}"; do
  uv run runpod up --name "$NAME" --eval mask --target "$TARGET" --gpu "$g" --max_hours "$HOURS" --data_centers "$DCS" > "$LOG" 2>&1 && { grep -E "^>>> 1x|host:" "$LOG"; exit 0; }
  grep -qE "no longer any instances|does not have the resources" "$LOG" || { echo "FAILED (not capacity): see $LOG"; exit 1; }
  echo "no capacity: $g"
done
echo "no card available"; exit 1
