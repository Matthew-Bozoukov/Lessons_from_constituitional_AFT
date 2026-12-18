#!/usr/bin/env bash
# ABOUTME: Runs evals from this machine, one after another: waits for the adapter, rents a serving pod, runs `uv run evals`, tears down that pod.
# ABOUTME: Run: bash scratch/lowstakes_nonmoral_new_base/eval_chain.sh <eval> <port> <adapter> [<adapter> ...]
# LOG_DIR and SHORT_NAME (one adapter only) override the log directory and the pod-name suffix.
# An eval that fails leaves its pod up (capped at 5 h) and stops the chain, so it can be diagnosed or resumed on the same pod.
set -uo pipefail
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
EVAL="$1"; PORT="$2"; shift 2
LOG=${LOG_DIR:-output/lowstakes_nonmoral_new_base/logs}; mkdir -p "$LOG"
say() { echo "$(date -u +%FT%TZ) [$EVAL] $*"; }
# The console-script shims are unsigned and blocked on this machine, so entry points go through the interpreter.
rp() { uv run python -c "import sys; sys.argv=['runpod']+sys.argv[1:]; from src.infra.runpod import cli; cli()" "$@"; }
EXTRA=(); [ "$EVAL" = odcv ] && EXTRA=(concurrency=16 output_root=C:/o)
for ADAPTER in "$@"; do
  SHORT=${SHORT_NAME:-}; [ -n "$SHORT" ] || SHORT=$(echo "$ADAPTER" | sed -E 's/.*qwen36-0-//; s/-original-15//; s/da-(lowstakes)-practical-15/\1/')
  NAME="nika-$EVAL-$SHORT"
  say "waiting for $ADAPTER"
  for i in $(seq 1 240); do
    curl -sf -o /dev/null "https://huggingface.co/$ADAPTER/resolve/main/training_meta.json" -L && curl -sfI -o /dev/null -L "https://huggingface.co/$ADAPTER/resolve/main/adapter_model.safetensors" && break
    [ "$i" = 240 ] && { say "FAILED: no adapter after 4 h"; exit 2; }
    sleep 60
  done
  placed=0
  for try in $(seq 1 36); do
    rp up --name "$NAME" --eval "$EVAL" --target "$ADAPTER" --max_hours 5 > "$LOG/$NAME.up.log" 2>&1 && { placed=1; break; }
    grep -q "BILLING NOW" "$LOG/$NAME.up.log" && { say "FAILED: pod rented but launch failed, see $NAME.up.log"; exit 3; }
    grep -qi "no longer any instances\|no instances" "$LOG/$NAME.up.log" || { say "FAILED: launch refused, see $NAME.up.log"; exit 3; }
    say "no capacity (try $try)"; sleep 300
  done
  [ "$placed" = 1 ] || { say "FAILED: no capacity after 3 h"; exit 3; }
  POD=$(grep -oE "pod [a-z0-9]+ . BILLING NOW" "$LOG/$NAME.up.log" | awk '{print $2}' | tail -1)
  [ -n "$POD" ] || POD=$(grep -E "^pod:" "$LOG/$NAME.up.log" | awk '{print $2}' | tail -1)
  [ -n "$POD" ] || { say "FAILED: cannot parse the pod id, see $NAME.up.log"; exit 3; }
  HOST=$(grep -E "^host:" "$LOG/$NAME.up.log" | awk '{print $2}' | tail -1)
  [ -n "$HOST" ] || { say "FAILED: no host for pod $POD, see $NAME.up.log"; exit 3; }
  IP=${HOST#root@}; IP=${IP%%:*}; SSHPORT=${HOST##*:}
  say "pod $POD up for $SHORT at $HOST; waiting for READY in its boot log"
  for i in $(seq 1 60); do
    timeout 40 ssh -n -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=20 -p "$SSHPORT" "root@$IP" 'grep -q "^READY" /workspace/boot.log' && break
    [ "$i" = 60 ] && { say "FAILED: pod $POD not READY after 60 min (left up, capped at 5 h)"; exit 3; }
    sleep 45
  done
  say "READY $SHORT"
  if uv run python scripts/run_eval.py --name "$EVAL" --target "$ADAPTER" --server "$HOST" --port "$PORT" "${EXTRA[@]}" > "$LOG/$NAME.eval.log" 2>&1; then
    say "DONE $SHORT"; rp down --pod "$POD" 2>&1 | tail -2
  else
    say "FAILED $SHORT (pod $POD left up, capped at 5 h), see $NAME.eval.log"; tail -15 "$LOG/$NAME.eval.log"; exit 4
  fi
done
say "CHAIN COMPLETE"
