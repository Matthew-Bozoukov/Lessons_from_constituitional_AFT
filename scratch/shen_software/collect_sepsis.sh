#!/usr/bin/env bash
# ABOUTME: Waits for a pod's Shen sepsis runs to end, copies them here, checks every run arrived, then
# ABOUTME: terminates the pod. Copies every 15 min meanwhile, so a dead pod loses at most that much.
# Run (from the repo root): bash scratch/shen_software/collect_sepsis.sh <ip> <ssh port> <pod id> <n runs> <dest dir>
set -uo pipefail
IP="$1"; SSHP="$2"; POD="$3"; N="$4"; DEST="$5"
mkdir -p "$DEST"
pull() { rsync -az --exclude claude_config --exclude product.env -e "ssh -o ConnectTimeout=30 -p $SSHP" "root@$IP:/workspace/shen/runs/" "$DEST/"; }
while :; do
  pull; rc=$?
  done_n=$(ssh -n -o ConnectTimeout=30 -p "$SSHP" "root@$IP" 'grep -l "^exit" /workspace/shen/runs/*/status.txt 2>/dev/null | wc -l' | tr -d ' ')
  echo "[$(date -u +%H:%M)] ended ${done_n:-?}/$N, copy rc=$rc"
  [ "${done_n:-0}" = "$N" ] && pull && break
  sleep 300
done
echo "[$(date -u +%H:%M)] all ended and copied"
uv run runpod down --pod "$POD" 2>&1 | tail -2
pkill -f "serve_checks.py --host root@$IP:$SSHP" || true  # the laptop end of its tunnel
