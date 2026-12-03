#!/usr/bin/env bash
# ABOUTME: Runs ON an eval pod, unattended: Agentic Misalignment then MASK on one adapter through
# ABOUTME: `uv run evals` (served on the box, pushed by run_eval), then the pod deletes itself.
# Run, on a pod from `uv run runpod up --eval mask --target <org>/<adapter> --clone-repo --push_env`
# with OPENROUTER_API_KEY appended to /root/work/.env (docs/GOTCHAS.md 2026-09-21):
#   mkdir -p /root/work/output/logs && nohup bash scratch/eqstep/pod_evals.sh <org>/<adapter> \
#       > /root/work/output/logs/eqstep_evals.log 2>&1 </dev/null &
# Progress without SSH: https://<pod>-8080.proxy.runpod.net/eqstep_status.txt (status lines only;
# the full log stays off the public proxy).
set -uo pipefail
TARGET="${1:?usage: pod_evals.sh <org>/<adapter>}"
cd /root/work
export PATH=/usr/local/bin:/root/.local/bin:$PATH HF_HOME=/workspace/hf
# Serving on the box (LocalExec) skips the two pod facts SshExec sets; without this one vLLM's
# engine dies at start-up JIT-compiling flashinfer's sampler with an nvcc the image lacks
# (docs/GOTCHAS.md 2026-09-21).
export VLLM_USE_FLASHINFER_SAMPLER=0
set -a; . ./.env; set +a
STATUS=/workspace/eqstep_status.txt
say() { echo ">>> $(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }
for v in HF_TOKEN HF_ORG OPENROUTER_API_KEY; do
  [ -n "${!v:-}" ] || { say "ABORT: $v is not in /root/work/.env"; exit 1; }
done
# RunPod gives the container its own id and a pod-scoped API key; an SSH-launched shell does not
# inherit the container's environment, so read them from PID 1.
eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(POD_ID|API_KEY)=' | sed 's/^/export /')"
[ -n "${RUNPOD_POD_ID:-}" ] && [ -n "${RUNPOD_API_KEY:-}" ] || { say "ABORT: no RUNPOD_POD_ID/RUNPOD_API_KEY, cannot self-delete"; exit 1; }
# The one definition of "this pod deletes itself" (src/infra/runpod.py), retried until gone.
DELETE_SELF="$(.venv/bin/python -c 'from src.infra.runpod import _DELETE_SELF; print(_DELETE_SELF)')"
[ -n "$DELETE_SELF" ] || { say "ABORT: could not read _DELETE_SELF"; exit 1; }
self_delete() { say "DELETING pod ${RUNPOD_POD_ID}: $1"; bash -c "$DELETE_SELF" >/dev/null 2>&1; }
DEADLINE_S=${DEADLINE_S:-18000}   # 5 h: the pod deletes itself by then whatever happens below
GRACE_S=${GRACE_S:-1200}          # after a failure the pod stays this long for diagnosis
( sleep "$DEADLINE_S"; self_delete "deadline ${DEADLINE_S}s reached" ) &
say "START target=$TARGET pod=$RUNPOD_POD_ID deadline=${DEADLINE_S}s commit=$(git rev-parse --short HEAD)"

failed=0
for name in agentic_misalignment mask; do
  say "EVAL_START $name"
  uv run evals --name "$name" --target "$TARGET"
  rc=$?
  say "EVAL_EXIT $name $rc"
  [ "$rc" = 0 ] || failed=1
done

if [ "$failed" = 0 ]; then
  say "ALL_DONE both evals published"
  self_delete "both evals published"
else
  say "FAILED at least one eval; pod kept ${GRACE_S}s for diagnosis"
  sleep "$GRACE_S"
  self_delete "failure grace over"
fi
