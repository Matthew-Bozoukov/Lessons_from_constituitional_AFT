#!/usr/bin/env bash
# ABOUTME: Unattended AM+MASK for one adapter: rents an eval pod (retrying "no instances" every 5 min), hands it the
# ABOUTME: OpenRouter key, starts scratch/eqstep/pod_evals.sh there, then polls the pod's status file until it is done or gone.
# Run (detached, from the repo root):
#   nohup bash scratch/base_style_da/overnight/am_mask_arm.sh <name> <org>/<adapter> <logdir> > <logdir>/<name>.driver.log 2>&1 </dev/null &
# With POD=<id> HOST=root@<ip>:<port> in the environment the launch is skipped and an already-booted pod is used.
# Status lines go to <logdir>/<name>.status; the last line is DONE <verdict> when this script is finished.
# The pod deletes ITSELF (pod_evals.sh on success or after a 20-minute grace on failure; the launcher's 5h cap otherwise);
# this script never terminates a pod, so a slow boot or a failed eval leaves it up for diagnosis within that cap.
set -uo pipefail
NAME="${1:?name}"; ADAPTER="${2:?org/adapter}"; LOG="${3:?logdir}"
mkdir -p "$LOG"
STATUS="$LOG/$NAME.status"
say() { echo "$(date -u +%FT%TZ) $*" >> "$STATUS"; }
cd "$(dirname "$0")/../../.." || exit 1
set -a; . ./.env; set +a
[ -n "${OPENROUTER_API_KEY:-}" ] || { say "DONE ABORT: no OPENROUTER_API_KEY in .env"; exit 1; }
DC=EU-FR-1,US-NC-1,EU-SE-1,EU-NL-1,EU-CZ-1,EU-RO-1,US-TX-3,US-KS-2,US-GA-2,CA-MTL-3

if [ -z "${POD:-}" ]; then
  placed=0
  for try in $(seq 1 48); do                     # up to 4 h of "no instances"
    uv run runpod up "$NAME" --eval mask --target "$ADAPTER" --clone-repo --push_env --max_hours 5 --data_centers "$DC" \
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
[ -n "$POD" ] && [ -n "$HOST" ] || { say "DONE ABORT: could not parse pod/host (pod='$POD' host='$HOST')"; exit 3; }
IP=${HOST#root@}; IP=${IP%%:*}; PORT=${HOST##*:}
say "POD $POD host $HOST adapter $ADAPTER"
SSH="ssh -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=30 -p $PORT root@$IP"

# The key goes over the SSH channel's stdin; it is never on a command line or in a log.
if ! printf 'OPENROUTER_API_KEY=%s\n' "$OPENROUTER_API_KEY" | $SSH 'cat >> /root/work/.env'; then
  say "DONE ABORT: ssh to $HOST failed (pod $POD left up; tear down by id if it is not needed)"; exit 4
fi
$SSH "mkdir -p /root/work/output/logs && cd /root/work && nohup bash scratch/eqstep/pod_evals.sh $ADAPTER > /root/work/output/logs/eqstep_evals.log 2>&1 </dev/null &" \
  || { say "DONE ABORT: could not start pod_evals.sh on $POD"; exit 5; }
say "STARTED pod_evals.sh on $POD; status https://$POD-8080.proxy.runpod.net/eqstep_status.txt"

URL="https://$POD-8080.proxy.runpod.net/eqstep_status.txt"
verdict=TIMEOUT
for i in $(seq 1 72); do                          # 6 h of 5-minute polls, past the pod's own 5 h cap
  sleep 300
  last=$(curl -s --max-time 30 "$URL" | tail -1)
  say "poll $i: ${last:-<no status>}"
  case "$last" in
    *"DELETING pod"*"evals published"*) verdict=PUBLISHED; break ;;
    *"DELETING pod"*) verdict=FAILED_THEN_DELETED; break ;;
    *FAILED*) verdict=FAILED; ;;              # keep polling: the pod deletes itself after its grace
    *ABORT*) verdict=ABORTED; break ;;
  esac
  if [ -z "$last" ] && ! uv run runpod pods 2>/dev/null | grep -q "$POD"; then
    say "pod $POD is no longer listed"; [ "$verdict" = TIMEOUT ] && verdict=GONE_NO_STATUS; break
  fi
done
say "DONE $verdict pod=$POD adapter=$ADAPTER"
