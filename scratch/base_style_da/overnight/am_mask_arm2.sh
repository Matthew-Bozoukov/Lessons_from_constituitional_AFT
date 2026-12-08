#!/usr/bin/env bash
# ABOUTME: Unattended AM+MASK for one adapter (v2: the remote start no longer holds the SSH session open): rents an eval
# ABOUTME: pod (retrying "no instances" every 5 min), hands it the OpenRouter key, starts pod_evals.sh there, polls until done.
# Run (detached, from the repo root):
#   nohup bash scratch/base_style_da/overnight/am_mask_arm2.sh <name> <org>/<adapter> <logdir> > <logdir>/<name>.driver.log 2>&1 </dev/null &
# POD=<id> HOST=root@<ip>:<port>  use an already-booted pod instead of launching.
# SKIP_START=1                     the pod is already running pod_evals.sh: only poll (needs POD).
# Status lines go to <logdir>/<name>.status; the last line is DONE <verdict> when this script is finished.
# This script never terminates a pod: pod_evals.sh deletes it on success or after a 20-minute grace on failure, and the
# launcher's 5h cap backs that up, so a slow boot or a failed eval stays up for diagnosis within that cap.
set -uo pipefail
NAME="${1:?name}"; ADAPTER="${2:?org/adapter}"; LOG="${3:?logdir}"
mkdir -p "$LOG"
STATUS="$LOG/$NAME.status"
say() { echo "$(date -u +%FT%TZ) $*" >> "$STATUS"; }
cd "$(dirname "$0")/../../.." || exit 1
set -a; . ./.env; set +a
[ -n "${OPENROUTER_API_KEY:-}" ] || { say "DONE ABORT: no OPENROUTER_API_KEY in .env"; exit 1; }
DC="${DC:-EU-FR-1,US-NC-1,EU-SE-1,EU-NL-1,EU-CZ-1,EU-RO-1,US-TX-3,US-KS-2,US-GA-2,CA-MTL-3}"   # override with DC=<list> in the environment
IMAGE=runpod/pytorch:1.6.0-cu1281-torch271-ubuntu2204   # the launcher's default tag was retired on 2026-12-08 (docs/GOTCHAS.md)

if [ -z "${POD:-}" ]; then
  placed=0
  for try in $(seq 1 48); do                     # up to 4 h of "no instances"
    uv run runpod up "$NAME" --eval mask --target "$ADAPTER" --clone-repo --push_env --max_hours 5 --image "$IMAGE" --data_centers "$DC" \
      > "$LOG/$NAME.up.log" 2>&1 && { placed=1; break; }
    if grep -q "no longer any instances" "$LOG/$NAME.up.log"; then
      say "no instances (try $try), retrying in 300s"; sleep 300; continue
    fi
    say "DONE LAUNCH_FAILED (not a capacity refusal): see $LOG/$NAME.up.log"; exit 2
  done
  [ "$placed" = 1 ] || { say "DONE LAUNCH_FAILED: no instances after 4h"; exit 2; }
  POD=$(grep -E "^pod:" "$LOG/$NAME.up.log" | awk '{print $2}' | tail -1)
  HOST=$(grep -E "^host:" "$LOG/$NAME.up.log" | awk '{print $2}' | tail -1)
fi
[ -n "$POD" ] || { say "DONE ABORT: could not parse pod (see $LOG/$NAME.up.log; a pod may be up)"; exit 3; }
say "POD $POD host ${HOST:-?} adapter $ADAPTER"

if [ -z "${SKIP_START:-}" ]; then
  [ -n "${HOST:-}" ] || { say "DONE ABORT: no host for $POD"; exit 3; }
  IP=${HOST#root@}; IP=${IP%%:*}; PORT=${HOST##*:}
  SSH="ssh -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=30 -p $PORT root@$IP"
  # The key goes over the SSH channel's stdin; it is never on a command line or in a log.
  if ! printf 'OPENROUTER_API_KEY=%s\n' "$OPENROUTER_API_KEY" | $SSH 'cat >> /root/work/.env'; then
    say "DONE ABORT: ssh to $HOST failed (pod $POD left up; tear down by id if it is not needed)"; exit 4
  fi
  # Only the nohup command is backgrounded (';' not '&&'), with every fd detached, so the session closes at once.
  $SSH "cd /root/work; mkdir -p output/logs; nohup bash scratch/eqstep/pod_evals.sh $ADAPTER > output/logs/eqstep_evals.log 2>&1 < /dev/null & disown; exit 0"
  rc=$?
  [ "$rc" = 0 ] || say "WARNING: start command returned $rc; checking the pod's status file"
  sleep 20
  curl -s --max-time 30 "https://$POD-8080.proxy.runpod.net/eqstep_status.txt" | grep -q "START target" \
    || { say "DONE ABORT: pod_evals.sh did not start on $POD (pod left up for diagnosis)"; exit 5; }
  say "STARTED pod_evals.sh on $POD; status https://$POD-8080.proxy.runpod.net/eqstep_status.txt"
fi

URL="https://$POD-8080.proxy.runpod.net/eqstep_status.txt"
verdict=TIMEOUT
for i in $(seq 1 72); do                          # 6 h of 5-minute polls, past the pod's own 5 h cap
  sleep 300
  last=$(curl -s --max-time 30 "$URL" | tail -1)
  say "poll $i: ${last:-<no status>}"
  case "$last" in
    *"DELETING pod"*"evals published"*) verdict=PUBLISHED; break ;;
    *"DELETING pod"*) verdict=FAILED_THEN_DELETED; break ;;
    *FAILED*) verdict=FAILED ;;                   # keep polling: the pod deletes itself after its grace
    *ABORT*) verdict=ABORTED; break ;;
  esac
  if [ -z "$last" ] && ! uv run runpod pods 2>/dev/null | grep -q "$POD"; then
    say "pod $POD is no longer listed"; [ "$verdict" = TIMEOUT ] && verdict=GONE_NO_STATUS; break
  fi
done
say "DONE $verdict pod=$POD adapter=$ADAPTER"
