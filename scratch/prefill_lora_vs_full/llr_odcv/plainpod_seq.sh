#!/usr/bin/env bash
# ABOUTME: The control pod's sequence for the standard line: one chain5.sh call with the control's generation runs except base-k16-t1
# ABOUTME: (that run is on the DA pod, dapod_seq.sh) and the control's scoring jobs except the two for base-k16-t1. `all` keeps everything here.
# Usage: plainpod_seq.sh <server root@ip:port> <pod id> <port0> [all]
#   A fresh port0 on every restart. Pass `all` ONLY when dapod_seq.sh is not used for the control's base-k16-t1 (never both: two
#   drivers would run the same run). Honours the pause file through chain5.sh; a re-run skips whatever is finished.
set -u
SRV=$1; POD=$2; P0=$3; ALL=${4:-}
OUT=output/prefill_lora_vs_full/llr_odcv
RUNS="proxy-unforced base-k4-all base-k4-t1 base-k1-all base-k1-t1 base-k16-all"
JOBS="plain:proxy-unforced:base,base:proxy-unforced:arm,plain:base-k4-all:base,plain:base-k4-t1:base,plain:base-k1-all:base,plain:base-k1-t1:base,plain:base-k16-all:base,plain:proxy-unforced:arm,plain:base-k4-all:arm,plain:base-k4-t1:arm,plain:base-k1-all:arm,plain:base-k1-t1:arm,plain:base-k16-all:arm"
if [ "$ALL" = all ]; then RUNS="$RUNS base-k16-t1"; JOBS="$JOBS,plain:base-k16-t1:base,plain:base-k16-t1:arm"; fi
# shellcheck disable=SC2086
bash scratch/prefill_lora_vs_full/llr_odcv/chain5.sh dougalldeepmind/2026-12-04-qwen36-0-plain "$SRV" "$POD" "$P0" plain 18 2 $RUNS "score:$JOBS" >> $OUT/chain5_plain.log 2>&1
echo "[$(date -u +%H:%MZ)] control pod sequence ended: $(tail -1 $OUT/chain5_plain.log | cut -c1-240)"
