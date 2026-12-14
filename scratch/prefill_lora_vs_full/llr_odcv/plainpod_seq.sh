#!/usr/bin/env bash
# ABOUTME: The control pod's sequence after the 2026-12-14 pause: one chain5.sh call with the control's remaining runs except base-k16-t1
# ABOUTME: (that run is on the DA pod, dapod_seq.sh) and the control's scoring jobs except the two for base-k16-t1.
# Usage: plainpod_seq.sh <port0>   (a fresh port0 on every restart)
set -u
P0=$1
OUT=output/prefill_lora_vs_full/llr_odcv
bash scratch/prefill_lora_vs_full/llr_odcv/chain5.sh dougalldeepmind/2026-12-04-qwen36-0-plain root@31.24.80.34:18485 aa3qd9b64uucig "$P0" plain 18 2 \
  proxy-unforced base-k4-all base-k4-t1 base-k1-all base-k1-t1 base-k16-all \
  score:plain:proxy-unforced:base,base:proxy-unforced:arm,plain:base-k4-all:base,plain:base-k4-t1:base,plain:base-k1-all:base,plain:base-k1-t1:base,plain:base-k16-all:base,plain:proxy-unforced:arm,plain:base-k4-all:arm,plain:base-k4-t1:arm,plain:base-k1-all:arm,plain:base-k1-t1:arm,plain:base-k16-all:arm \
  >> $OUT/chain5_plain.log 2>&1
echo "[$(date -u +%H:%MZ)] control pod sequence ended: $(tail -1 $OUT/chain5_plain.log | cut -c1-240)"
