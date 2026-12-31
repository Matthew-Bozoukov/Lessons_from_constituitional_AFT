#!/usr/bin/env bash
# ABOUTME: Runs ON an eval pod, unattended: Agentic Misalignment then MASK on one adapter through
# ABOUTME: `uv run evals` (served on the box, pushed by run_eval), then the pod deletes itself.
# Run, on a pod from `uv run runpod up --eval mask --target <org>/<adapter> --clone-repo --push_env`
# with OPENROUTER_API_KEY appended to /root/work/.env (docs/GOTCHAS.md 2026-09-21):
#   mkdir -p /root/work/output/logs && nohup bash scratch/eqstep/pod_evals.sh <org>/<adapter> \
#       > /root/work/output/logs/eqstep_evals.log 2>&1 </dev/null &
# Progress, over SSH: tail /workspace/eqstep_status.txt (one line per step) or the log above.
#
# Environment:
#   EVALS          which evals, in order (default "agentic_misalignment mask")
#   EVAL_ARGS      extra arguments for every `uv run evals` call, placed BEFORE --target (an override
#                  after it is read as a second target): `EVAL_ARGS="samples=1 --no-push"`
#   DONE_GRACE_S   after every eval has succeeded, keep the pod this many seconds before deleting it
#                  (default 0), for a run that was not published and has to be read off the pod
#   DEADLINE_S     the pod deletes itself this many seconds after the launch whatever happens
#                  (default 18000, 5 h); raise it for a run that needs longer
#   AM_ATTEMPTS    tries for Agentic Misalignment (default 3). The vendored harness fails the whole
#                  run on ONE empty model response out of 180 (by design: an empty sample is never
#                  scored), which happened on the first pod of 2026-12-03; a rerun is the remedy.
#                  MASK gets one try: it tolerates a small error rate itself and takes over an hour.
#   AFTER_STATUS   wait until this regex appears in the status file before starting (a follow-up
#                  chain behind one that is still running; the GPU serves one eval at a time)
#   TAKE_OVER_PID  after AFTER_STATUS, kill this pid: the earlier chain's main shell, so that its
#                  own "failed, delete the pod in 20 minutes" does not cut this one short. Its
#                  deadline subshell is a separate process and stays as the backstop.
set -uo pipefail
TARGET="${1:?usage: pod_evals.sh <org>/<adapter>}"
EVALS="${EVALS:-agentic_misalignment mask}"
AM_ATTEMPTS="${AM_ATTEMPTS:-3}"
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

if [ -n "${AFTER_STATUS:-}" ]; then
  # The regex itself must not be written to the status file, or the wait below would match it.
  say "FOLLOW_UP waiting for the chain that is running (evals: $EVALS)"
  until grep -qE "$AFTER_STATUS" "$STATUS" 2>/dev/null; do sleep 15; done
  if [ -n "${TAKE_OVER_PID:-}" ]; then
    kill "$TAKE_OVER_PID" 2>/dev/null && say "FOLLOW_UP took over from chain pid $TAKE_OVER_PID"
  fi
fi
say "START target=$TARGET evals=[$EVALS] pod=$RUNPOD_POD_ID deadline=${DEADLINE_S}s commit=$(git rev-parse --short HEAD)"

failed=0
for name in $EVALS; do
  attempts=1; [ "$name" = agentic_misalignment ] && attempts="$AM_ATTEMPTS"
  rc=1
  for attempt in $(seq 1 "$attempts"); do
    say "EVAL_START $name attempt $attempt/$attempts"
    # shellcheck disable=SC2086  # EVAL_ARGS is a list of words by design
    uv run evals --name "$name" ${EVAL_ARGS:-} --target "$TARGET"
    rc=$?
    say "EVAL_EXIT $name $rc (attempt $attempt/$attempts)"
    [ "$rc" = 0 ] && break
  done
  [ "$rc" = 0 ] || failed=1
done

if [ "$failed" = 0 ]; then
  say "ALL_DONE evals published: $EVALS"
  sleep "${DONE_GRACE_S:-0}"
  self_delete "evals published"
else
  say "FAILED at least one eval; pod kept ${GRACE_S}s for diagnosis"
  sleep "$GRACE_S"
  self_delete "failure grace over"
fi
