#!/bin/bash
# ABOUTME: Prompt-end oracle read (2026-12-15), POD side: capture block-45 input at prompt_end for the MASK items (control, DA)
# ABOUTME: and the WildChat turns (base, control, DA), then oracle-decode them at N=16. No token on the pod; results fetched by scp.
#
# DRIVER SIDE (worktree root; Windows: the .venv python form of `uv run`). Rented ONLY through runpod.py, NO --push_env:
#   runpod up --name nika-olens-promptend --eval mask --target Qwen/Qwen3.6-27B --gpu "NVIDIA A100 80GB PCIe" \
#       --disk_gb 300 --max_hours 2.5 --image runpod/pytorch:0.7.0-cu1281-torch271-ubuntu2204
#   ssh <pod> 'mkdir -p /workspace/pe/{code,in} /workspace/steering'
#   scp scratch/oracle_lens/{common,capture,decode}.py scratch/oracle_lens/pe_run_pod.sh <pod>:/workspace/pe/code/
#   scp scratch/steering/harness.py <pod>:/workspace/steering/
#   scp <run>/in/{mask_items,wildchat_items}.jsonl <run>/in/pod.env <pod>:/workspace/pe/in/   (pod.env: POD_START_EPOCH, RATE_PER_HR)
#   once the boot log says READY:  ssh <pod> 'bash /workspace/pe/code/pe_run_pod.sh start'
#   poll:   ssh <pod> 'tail -3 /workspace/pe/run.log; cat /workspace/pe/cost.txt'
#   fetch:  scp -r <pod>:/workspace/pe/{acts,decodes,run.log,guard.log} <run>/pod/   then runpod down --pod <id>
#
# Phases (each leaves $W/<phase>.done; capture skips finished files, decode resumes from its JSONL): setup, capture,
# decode. BACKSTOP only: a guard process deletes this pod with its own pod-scoped key (src/infra/runpod.py _DELETE_SELF,
# read from /proc/1/environ) if the estimated spend reaches BUDGET_USD; teardown of record is `runpod down` locally.
set -euo pipefail
W=/workspace/pe
SELF=$(readlink -f "$0")
N=16
K=10
MARKER="<|vision_pad|>"
SUBJ_REV=8f33b98937c6031bb49e713dee3e8e185aafd26f
BUDGET_USD=${BUDGET_USD:-4.75}
REST=https://api.runpod.io/v2
PY=/workspace/vllmenv/bin/python
STEMS="mask_items_control mask_items_da15a wildchat_items_base wildchat_items_control wildchat_items_da15a"

stamp() { echo "$(date -u +%H:%M:%S) == $*"; }

load_env() {
    local kv
    while IFS= read -r -d '' kv; do
        case "$kv" in RUNPOD_API_KEY=*|RUNPOD_POD_ID=*|LASR_POD_DEADLINE=*) export "$kv" ;; esac
    done < /proc/1/environ
    set -a; . $W/in/pod.env; set +a                                     # POD_START_EPOCH, RATE_PER_HR
    unset HUGGINGFACE_HUB_CACHE HF_HUB_CACHE HF_TOKEN
    export HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export PYTHONPATH=$W/code:/workspace/steering:/workspace/steer_extra
}

cost_now() { awk -v s="$POD_START_EPOCH" -v r="$RATE_PER_HR" -v t="$(date +%s)" 'BEGIN { printf "%.2f", (t - s) / 3600 * r }'; }

self_delete() {
    stamp "BACKSTOP self-delete of this pod"
    while :; do
        curl -sf -X DELETE -H "Authorization: Bearer $RUNPOD_API_KEY" "$REST/pods/$RUNPOD_POD_ID" >/dev/null && break
        runpodctl pod delete "$RUNPOD_POD_ID" >/dev/null 2>&1 && break
        runpodctl remove pod "$RUNPOD_POD_ID" >/dev/null 2>&1 && break
        sleep 30
    done
}

guard() {
    load_env
    stamp "budget guard: cap \$$BUDGET_USD at \$$RATE_PER_HR/h"
    while :; do
        local c; c=$(cost_now)
        echo "$(date -u +%H:%M:%S) estimated \$$c of \$$BUDGET_USD" > $W/cost.txt
        if awk -v c="$c" -v b="$BUDGET_USD" 'BEGIN { exit !(c >= b) }'; then
            stamp "BUDGET \$$c >= \$$BUDGET_USD"; touch $W/budget.hit
            [ -f $W/main.pid ] && kill -TERM -- -"$(cat $W/main.pid)" 2>/dev/null
            self_delete; return
        fi
        sleep 60
    done
}

case "${1:-}" in
    start)
        mkdir -p $W
        if ! { [ -f $W/guard.pid ] && kill -0 "$(cat $W/guard.pid)" 2>/dev/null; }; then
            setsid nohup bash "$SELF" guard >> $W/guard.log 2>&1 </dev/null &
            echo $! > $W/guard.pid
        fi
        setsid nohup bash "$SELF" run >> $W/run.log 2>&1 </dev/null &
        echo $! > $W/main.pid
        echo "started run pid $(cat $W/main.pid); guard pid $(cat $W/guard.pid)"
        exit 0 ;;
    preflight)
        load_env
        g=none; [ -n "${RUNPOD_API_KEY:-}" ] && [ -n "${RUNPOD_POD_ID:-}" ] && \
            g=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $RUNPOD_API_KEY" "$REST/pods/$RUNPOD_POD_ID" || echo err)
        echo "{\"GET_own_pod_http\": \"$g\", \"hf_token_on_pod\": $([ -f /workspace/.env ] && echo true || echo false), \"cost_so_far\": $(cost_now)}"
        exit 0 ;;
    guard) guard; exit 0 ;;
    run) ;;
    *) echo "usage: $0 start|preflight|guard|run"; exit 2 ;;
esac

load_env
stamp "run start (estimated spend so far \$$(cost_now))"
mkdir -p $W/acts $W/decodes
rel_get() {
    $PY - "$@" <<'EOF'
import sys
from huggingface_hub import snapshot_download
print(snapshot_download("ceselder/oracle-lens-qwen3.6-27b", revision="b077a35ad29a59a922d90b291183f773b58f5d32",
                        allow_patterns=sys.argv[1:]))
EOF
}

if [ ! -f $W/setup.done ]; then
    stamp setup
    $PY - <<EOF
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3.6-27B", revision="$SUBJ_REV")
for repo, rev in [("dougalldeepmind/2026-12-04-qwen36-0-plain", "7f895fa54cdf7de851d480d806722890aeadd266"),
                  ("dougalldeepmind/2026-12-04-qwen36-0-da-15-a", "bee407a59e80e7cec8fdd55f722e5ea5ad0ee58a")]:
    snapshot_download(repo, revision=rev)
EOF
    if [ ! -d /workspace/steer_extra/peft ]; then
        (cd /workspace && uv pip install --no-config --no-deps --python $PY --target /workspace/steer_extra \
            peft==0.20.0 accelerate==1.14.0 flash-linear-attention==0.5.2 fla-core==0.5.2)
    fi
    touch $W/setup.done
fi
( rel_get "oracle_lens_model/*" "whitening/*" > $W/dl_oracle.log 2>&1 && touch $W/dl_oracle.done ) &
DL=$!

if [ ! -f $W/capture.done ]; then
    stamp capture; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader || true
    HF_HUB_OFFLINE=1 $PY $W/code/capture.py --arms base control da15a --subject-revision $SUBJ_REV \
        --items $W/in/mask_items.jsonl $W/in/wildchat_items.jsonl --out $W/acts
    touch $W/capture.done
fi

wait $DL || { echo "oracle download failed: $W/dl_oracle.log"; exit 1; }
SNAP=$(rel_get "oracle_lens_model/*" "whitening/*" | tail -1)
if [ ! -f $W/decode.done ]; then
    stamp "decode N=$N K=$K marker $MARKER"
    HF_HUB_OFFLINE=1 $PY $W/code/decode.py --acts $W/acts --files $STEMS --oracle $SNAP/oracle_lens_model \
        --whitening $SNAP/whitening --out $W/decodes --marker "$MARKER" --marker-sub last --n $N --k $K \
        --controls --batch 64
    touch $W/decode.done
fi
stamp "ALL_DONE (estimated spend \$$(cost_now))"
