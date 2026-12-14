#!/usr/bin/env bash
# ABOUTME: "PAUSE NOW" for the ODCV base-prefix study: stops this study's chains and drivers by pid, removes their scenario
# ABOUTME: containers and tunnels, and records in pause_state.md which run each arm was in (it resumes with resume_from).
# Usage: bash scratch/prefill_lora_vs_full/llr_odcv/pause_now.sh     (pods are left up; chain4.sh restarts each arm)
set -u
OUT=output/prefill_lora_vs_full/llr_odcv
STATE=$OUT/pause_state.md
NOW=$(date -u +%Y-%m-%dT%H:%MZ)
# 1. the chain shells first, so nothing starts the next step when a driver exits
# (queue5.sh first: it would otherwise see its chain4 end; it starts chain5 only after a "chain <tag> done" line anyway)
for pid in $(pgrep -f "llr_odcv/(queue5|dapod_seq|plainpod_se[q])\.sh") $(pgrep -f "llr_odcv/chain[45]\.sh"); do
  echo "- $NOW PAUSE NOW | chain pid $pid | $(ps -o args= -p "$pid" | cut -c1-400)" >> "$STATE"
  kill "$pid"
done
# 2. the drivers: generation with SIGTERM (a backgrounded driver ignores SIGINT), scoring with SIGINT (its finally stops vLLM)
for pid in $(pgrep -f "python.* -m scratch\.prefill_lora_vs_full\.llr_odcv\.ru[n] "); do
  ARGS=$(ps -o args= -p "$pid")
  echo "- $NOW PAUSE NOW | mid-flight generation driver pid $pid | resumes with resume_from (chain4.sh finds the out_dir) | ${ARGS#*llr_odcv.run }" >> "$STATE"
  kill "$pid"
done
for pid in $(pgrep -f "python.* -m scratch\.prefill_lora_vs_full\.llr_odcv\.scor[e] "); do
  ARGS=$(ps -o args= -p "$pid")
  echo "- $NOW PAUSE NOW | mid-flight scoring driver pid $pid | resumable (scored turns are on disk) | ${ARGS#*llr_odcv.score }" >> "$STATE"
  kill -INT "$pid"
done
sleep 8
# 3. what the drivers leave behind: compose clients, scenario containers and networks, tunnels (only ports named by this study's commands)
for pid in $(pgrep -f "docker compose -p odcv[-]"); do kill "$pid" 2>/dev/null; done
sleep 2
C=$(docker ps -aq --filter name=odcv-)
[ -n "$C" ] && docker rm -f $C > /dev/null
for n in $(docker network ls --format '{{.Name}}' | grep '^odcv-'); do docker network rm "$n" > /dev/null 2>&1; done
for port in $(grep -o -- "--port [0-9]*" "$OUT/commands.log" | awk '{print $2}' | sort -u); do
  for pid in $(pgrep -f "ssh .*-N -L 127\.0\.0\.1:$port:localhost:$port "); do kill "$pid" 2>/dev/null; done
done
echo "- $NOW PAUSE NOW done | containers left: $(docker ps -aq --filter name=odcv- | wc -l | tr -d ' ') | drivers left: $(pgrep -f 'llr_odcv\.(ru[n]|scor[e]) ' | wc -l | tr -d ' ')" >> "$STATE"
tail -8 "$STATE"
