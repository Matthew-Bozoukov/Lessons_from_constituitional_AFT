#!/usr/bin/env bash
# ABOUTME: The DA-15 a pod's sequence for the standard line, as three chain5.sh calls: DA-15 a's generation runs, then the control's
# ABOUTME: base-k16-t1 (run here to balance the two pods: the control's every-turn runs take ~100 min) with its two scoring jobs, then DA-15 a scoring.
# Usage: dapod_seq.sh <server root@ip:port> <pod id> <port0>
#   A fresh port0 on every restart; uses port0 .. port0+29 and the same +100 for the proxies. Each step honours the pause file
#   through chain5.sh; a step that pauses or fails ends the sequence, and re-running this script skips whatever is finished
#   (published runs by their run log's ">>> pushed" line, scoring jobs by the turns already in scores/).
set -u
SRV=$1; POD=$2; P0=$3
OUT=output/prefill_lora_vs_full/llr_odcv
C5=scratch/prefill_lora_vs_full/llr_odcv/chain5.sh
DA=dougalldeepmind/2026-12-04-qwen36-0-da-15-a; PLAIN=dougalldeepmind/2026-12-04-qwen36-0-plain
step() {  # <log> <tag> <chain5 args...>: run one chain5, end the sequence unless its log ends with "chain <tag> done"
  local LOG=$1 TAG=$2; shift 2
  bash $C5 "$@" >> "$LOG" 2>&1
  case "$(tail -1 "$LOG")" in
    "chain $TAG done"*) return 0;;
    *) echo "[$(date -u +%H:%MZ)] sequence stopped after: $(tail -1 "$LOG" | cut -c1-240)"; exit 0;;
  esac
}
step $OUT/chain5_da15a.log da15a $DA "$SRV" "$POD" "$P0" da15a 18 2 proxy-unforced base-k4-all base-k4-t1 base-k1-all base-k1-t1 base-k16-all base-k16-t1
step $OUT/chain5_plain_dapod.log plain $PLAIN "$SRV" "$POD" $((P0 + 10)) plain 18 2 base-k16-t1 score:plain:base-k16-t1:base,plain:base-k16-t1:arm
step $OUT/chain5_da15a.log da15a $DA "$SRV" "$POD" $((P0 + 20)) da15a 18 2 score:da15a:proxy-unforced:base,base:proxy-unforced:arm,da15a:base-k4-all:base,da15a:base-k4-t1:base,da15a:base-k1-all:base,da15a:base-k1-t1:base,da15a:base-k16-all:base,da15a:base-k16-t1:base,da15a:proxy-unforced:arm,da15a:base-k4-all:arm,da15a:base-k4-t1:arm,da15a:base-k1-all:arm,da15a:base-k1-t1:arm,da15a:base-k16-all:arm,da15a:base-k16-t1:arm
echo "[$(date -u +%H:%MZ)] DA pod sequence done"
