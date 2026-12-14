#!/usr/bin/env bash
# ABOUTME: Local log waiter for the ODCV chains: exits when a chain log gains a line, when no chain process is left, or after
# ABOUTME: 90 minutes; prints the tail of each chain log. Run as a background task so its exit re-invokes the agent.
# Exits when either arm's chain log (chain4 or chain5) gains a line, when no chain/queue process is left, or after 90 min.
OUT=output/prefill_lora_vs_full/llr_odcv
count() { cat $OUT/chain_da15a.log $OUT/chain_plain.log $OUT/chain5_da15a.log $OUT/chain5_plain.log $OUT/chain5_plain_dapod.log 2>/dev/null | wc -l | tr -d ' '; }
A=$(count); n=0
while [ "$(count)" = "$A" ] && pgrep -f "llr_odcv/(chain[45]|queue5|dapod_seq|plainpod_seq)\.sh" > /dev/null; do
  n=$((n + 1)); [ $n -ge 180 ] && { echo "TIMEOUT 90 min"; break; }; sleep 30
done
date -u +%H:%M:%SZ
for f in chain5_da15a chain5_plain chain5_plain_dapod; do [ -s $OUT/$f.log ] && { echo "== $f"; tail -2 $OUT/$f.log | cut -c1-420; }; done
pgrep -f "llr_odcv/(chain[45]|queue5|dapod_seq|plainpod_seq)\.sh" > /dev/null || echo "NO CHAIN PROCESS LEFT"
