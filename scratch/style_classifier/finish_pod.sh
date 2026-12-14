#!/usr/bin/env bash
# ABOUTME: Runs ON a pod beside run_queue.sh and push_runs.sh: after the queue's runs are on the Hub it uploads the saved checkpoint and the logs, verifies every
# ABOUTME: local file against the Hub (size, and sha256 where the Hub stores one), and only then deletes THIS pod. Any doubt (a failed run, a mismatch) leaves the pod up.
# Why: the laptop that would tear the pod down was about to be closed for an hour (2026-12-14), and an idle pod for that hour would have exceeded the budget.
# Run: ssh -p <port> root@<ip> 'cd /workspace/sc; nohup bash finish_pod.sh main|cm <saved run> <org>/<model repo> <org>/<runs repo> [dry] > logs/finish_<part>.log 2>&1 </dev/null & disown; exit 0'
# With a sixth word `dry` it runs the checks it can run now (API key works, Hub reachable) and deletes nothing.
set -uo pipefail
PART="${1:?part}"; RUN="${2:?run}"; export MODEL_REPO="${3:?model repo}"; export RUNS_REPO="${4:?runs repo}"; DRY="${5:-}"
export PART RUN
cd /workspace/sc
set -a; . /workspace/.env; set +a
export HF_HOME=/workspace/hf
PY=/workspace/vllmenv/bin/python
say() { echo "FINISH $(date -u +%FT%TZ) $*"; }
# The pod's own id and its pod-scoped API key live in the container's environment (PID 1), not in an SSH shell's.
eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(POD_ID|API_KEY)=' | sed 's/^/export /')"
code=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer ${RUNPOD_API_KEY:-}" "https://api.runpod.io/v2/pods/${RUNPOD_POD_ID:-none}")
say "pod ${RUNPOD_POD_ID:-?}: API answers $code for this pod's record"
[ "$code" = 200 ] || { say "cannot reach the RunPod API with the pod's key; nothing will be deleted"; exit 1; }
if [ "$DRY" = dry ]; then say "dry run: stopping here"; exit 0; fi
for _ in $(seq 1 360); do
  grep -q "PUSH DONE" "logs/push_$PART.log" 2>/dev/null && break
  grep -q "gave up" "logs/push_$PART.log" 2>/dev/null && break
  sleep 30
done
grep -q "PUSH DONE" "logs/push_$PART.log" 2>/dev/null || { say "the runs were not pushed; pod left up"; exit 1; }
grep -q "FAILED" "logs/queue_$PART.log" && { say "a run FAILED in the queue; pod left up"; exit 1; }
$PY upload_model.py "$RUN" "$MODEL_REPO" || { say "checkpoint upload failed; pod left up"; exit 1; }
$PY - <<'PY' || { say "verification failed; pod left up"; exit 1; }
import hashlib, json, os, sys
from pathlib import Path
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
part, run = os.environ["PART"], os.environ["RUN"]
api.upload_folder(folder_path="logs", path_in_repo=f"logs/{part}", repo_id=os.environ["RUNS_REPO"], repo_type="dataset", commit_message=f"pod logs ({part})")
bad = []
# every run trained, none diverged
for d in sorted(Path("runs").iterdir()):
    if not (d / "DONE").exists():
        bad.append(f"{d.name}: no DONE")
    elif json.load(open(d / "meta.json"))["best"]["dev_macro_f1"] < 0.5:
        bad.append(f"{d.name}: dev macro-F1 below 0.5")
def check(repo, repo_type, local_root, prefix):
    files = [p for p in sorted(Path(local_root).rglob("*")) if p.is_file()]
    info = {i.path: i for i in api.get_paths_info(repo, [f"{prefix}{p.relative_to(local_root).as_posix()}" for p in files], repo_type=repo_type)}
    for p in files:
        key = f"{prefix}{p.relative_to(local_root).as_posix()}"
        i = info.get(key)
        if i is None or i.size != p.stat().st_size:
            bad.append(f"{repo}:{key}: missing or size differs")
        elif i.lfs is not None and i.lfs.sha256 != hashlib.sha256(p.read_bytes()).hexdigest():
            bad.append(f"{repo}:{key}: sha256 differs")
    return len(files)
n = check(os.environ["RUNS_REPO"], "dataset", "runs", "runs/")
m = check(os.environ["MODEL_REPO"], "model", f"runs/{run}/model", "")
print(f"VERIFIED {n} run files and {m} checkpoint files against the Hub; problems: {bad}")
sys.exit(1 if bad else 0)
PY
say "everything this pod produced is on the Hub and verified; deleting pod $RUNPOD_POD_ID"
for _ in $(seq 1 20); do
  curl -sf -o /dev/null -X DELETE -H "Authorization: Bearer $RUNPOD_API_KEY" "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID" && break
  sleep 30
done
