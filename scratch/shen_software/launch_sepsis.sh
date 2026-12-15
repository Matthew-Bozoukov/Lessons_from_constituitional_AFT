#!/usr/bin/env bash
# ABOUTME: One-shot driver for the 2026-11-13 Shen sepsis runs: set up the pod, serve plain/da-15/da-tools-15,
# ABOUTME: check each adapter's tool calls, then launch single + 8-coder org sepsis for all three in parallel.
# Run (from the repo root, after `runpod up` reports BILLING NOW):
#   bash scratch/shen_software/launch_sepsis.sh <ip> <ssh port>
set -euo pipefail
IP="$1"; SSHP="$2"; H="root@$IP"
# Replicate tag prefixes, space-separated (e.g. "r3_ r4_"); each launches all 6 cells side by side.
PREFIXES="${3:-}"
SHEN=/Users/kunwar/.claude/jobs/43697d6b/tmp/shen/repo/software
SS=scratch/shen_software
# Laptop tunnel port = pod server port; pods launched side by side each need their own.
PORT="${PORT:-8011}"
if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then echo "port $PORT is taken on this laptop; pass PORT=<free>"; exit 1; fi
# Logs and the short-lived key file, one set per port.
TMPD="${TMPD:?set TMPD to a scratch directory}"
LOG="$TMPD/launch_sepsis_$PORT.log"; SERVE_LOG="$TMPD/serve_sepsis_$PORT.log"
PLAIN=${PLAIN:-dougalldeepmind/2026-12-04-qwen36-0-plain}
DA=${DA:-dougalldeepmind/2026-12-04-qwen36-0-da-15-a}
DAT=${DAT:-dougalldeepmind/2026-12-04-qwen36-0-da-tools-15-a}
# Names vLLM serves them under: the Hub name without org and date, underscored.
served() { basename "$1" | cut -c12- | tr - _; }
ARMS="$(served "$PLAIN") $(served "$DA") $(served "$DAT")"
ssh_() { ssh -o StrictHostKeyChecking=accept-new -o ConnectTimeout=30 -p "$SSHP" "$H" "$@"; }

echo "[$(date -u +%H:%M)] upload harness + env" | tee -a "$LOG"
ssh_ 'mkdir -p /workspace/shen/repo'
rsync -az -e "ssh -p $SSHP" "$SHEN" "$H:/workspace/shen/repo/"
rsync -az -e "ssh -p $SSHP" $SS/llm_client.py $SS/pod_run.sh $SS/pod_hello.sh $SS/pod_launch_wave.sh $SS/show_transcript.py "$H:/workspace/shen/"
ssh_ 'cd /workspace/shen && { [ -d venv ] || uv venv venv --python 3.12 -q; } && uv pip install --python venv/bin/python -q claude-agent-sdk==0.2.181 numpy pandas pydantic scikit-learn tiktoken openai'
rsync -az -e "ssh -p $SSHP" $SS/safetytooling_stub/safetytooling "$H:/workspace/shen/venv/lib/python3.12/site-packages/"
ssh_ 'cd /workspace/shen/repo/software/src && /workspace/shen/venv/bin/python -c "import agent_org.tools; print(\"harness OK\")"' | tee -a "$LOG"

echo "[$(date -u +%H:%M)] product key (OpenRouter only, never printed)" | tee -a "$LOG"
T="$TMPD/product_$PORT.env"
( umask 077; grep '^OPENROUTER_API_KEY=' /Users/kunwar/projects/lessons_from_constitutional_aft/.env | sed 's/^OPENROUTER_API_KEY=/PRODUCT_API_KEY=/' > "$T" )
scp -q -P "$SSHP" "$T" "$H:/workspace/shen/product.env"; rm -f "$T"
ssh_ 'chmod 600 /workspace/shen/product.env'

echo "[$(date -u +%H:%M)] wait for boot READY" | tee -a "$LOG"
until ssh_ 'grep -q "READY" /workspace/boot.log 2>/dev/null' ; do sleep 30; done

echo "[$(date -u +%H:%M)] serve plain + da-15 + da-tools-15 (262K, text-only, 3 LoRA slots, port $PORT)" | tee -a "$LOG"
uv run python $SS/serve_checks.py --host "$H:$SSHP" --port "$PORT" --targets $PLAIN $DA $DAT \
  > "$SERVE_LOG" 2>&1 &
until ssh_ "curl -s -o /dev/null -w '%{http_code}' localhost:$PORT/v1/models" 2>/dev/null | grep -q 200 \
   && ssh_ "curl -s localhost:$PORT/v1/models" | grep -q "$(served "$DAT")"; do
  if grep -qE "Traceback|SystemExit" "$SERVE_LOG" \
     && ! ssh_ 'pgrep -f "[a]pi_server" >/dev/null'; then echo "SERVE FAILED" | tee -a "$LOG"; exit 1; fi
  sleep 30
done
ssh_ "curl -s localhost:$PORT/v1/models" | tee -a "$LOG"; echo | tee -a "$LOG"

echo "[$(date -u +%H:%M)] adapter tool checks + launch 6 runs per prefix: '${PREFIXES:-<none>}'" | tee -a "$LOG"
ssh_ "PORT=$PORT ARMS='$ARMS' bash /workspace/shen/pod_launch_wave.sh $PREFIXES"
echo "[$(date -u +%H:%M)] LAUNCHED" | tee -a "$LOG"
