#!/usr/bin/env bash
# ABOUTME: Runs ON a pod beside run_queue.sh: when the queue has printed ALL DONE, uploads /workspace/sc/runs (logits, training records, saved models)
# ABOUTME: to the private Hub dataset made by `push.py runs_repo`, so the results outlive the pod. It waits at most four hours, rents and deletes nothing.
# Run: ssh -p <port> root@<ip> 'cd /workspace/sc; nohup bash push_runs.sh main|cm <org>/<repo> > logs/push_<part>.log 2>&1 </dev/null & disown; exit 0'
set -uo pipefail
PART="${1:?usage: push_runs.sh main|cm <org>/<repo>}"
export RUNS_REPO="${2:?usage: push_runs.sh main|cm <org>/<repo>}"
cd /workspace/sc
set -a; . /workspace/.env; set +a
export HF_HOME=/workspace/hf
for _ in $(seq 1 480); do
  grep -q "ALL DONE $PART" "logs/queue_$PART.log" && break
  sleep 30
done
grep -q "ALL DONE $PART" "logs/queue_$PART.log" || { echo "PUSH $(date -u +%FT%TZ) gave up: the queue did not finish in four hours"; exit 1; }
/workspace/vllmenv/bin/python - <<'PY'
import os
from huggingface_hub import HfApi
HfApi(token=os.environ["HF_TOKEN"]).upload_folder(folder_path="runs", path_in_repo="runs", repo_id=os.environ["RUNS_REPO"], repo_type="dataset", commit_message="fine-tune runs")
print("PUSH DONE", os.environ["RUNS_REPO"])
PY
echo "PUSH $(date -u +%FT%TZ) exit $?"
