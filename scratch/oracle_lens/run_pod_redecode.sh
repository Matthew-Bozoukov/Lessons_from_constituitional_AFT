#!/bin/bash
# ABOUTME: Oracle-lens RE-DECODE on saved block-45 activations, autonomous on the pod: decode.py at a new N (default 16) on a
# ABOUTME: fixed plan, early format gate, score.py, compare_n.py, Hub push after every phase, then the pod deletes itself.
#
# DRIVER SIDE (repo root; Windows: the .venv python form of `uv run`). Rented ONLY through runpod.py:
#   uv run runpod up --name nika-oracle-lens-n16 --eval mask --target Qwen/Qwen3.6-27B --gpu "NVIDIA A100 80GB PCIe" \
#       --disk_gb 350 --max_hours 4 --image runpod/pytorch:0.7.0-cu1281-torch271-ubuntu2204 --push_env
#     (the boot's vLLM venv is the python here; its subject pull is reused by the reconstructor's 6a9e13bd snapshot.
#      --push_env writes HF_TOKEN + HF_ORG to /workspace/.env, and the boot serves /workspace on a PUBLIC :8080 proxy:
#      move it out at once:  ssh <pod> 'mv /workspace/.env /root/.pod_env && chmod 600 /root/.pod_env'.
#      Run `up` from a directory whose .env holds only HF_TOKEN, HF_ORG and RUNPOD_API_KEY: push_hf_env also sends
#      the W&B trio whenever the .env in the CURRENT directory has it.)
#   the plan: decode.py --acts <N=8 run>/acts --control-rows 1000 --control-all v0_chat v2_topics --plan-out plan_full.jsonl
#     (no GPU; reproduces the N=8 run's keys, shuffle donors and randn seeds), filtered to the STEMS rows -> plan.jsonl
#   the card: publish.py --mode card --date <today> --commit <origin sha> --n8-revision <rev> --out-dir <dir>
#     -> README.md + hub.json (the minted repo id)
#   the N=8 reference for compare_n.py: <N=8 run>/{decodes,scores} filtered to the plan's keys + acts/<stem>_meta.jsonl
#   ssh <pod> 'mkdir -p /workspace/oracle16/{code,acts,in,n8}'
#   scp scratch/oracle_lens/*.py scratch/oracle_lens/*.yaml scratch/oracle_lens/*.sh <pod>:/workspace/oracle16/code/
#   scp <N=8 run>/acts/{<stem>.npy,<stem>_meta.jsonl for each STEMS} <pod>:/workspace/oracle16/acts/
#   scp plan.jsonl README.md hub.json pod.env <pod>:/workspace/oracle16/in/   (pod.env: POD_START_EPOCH, RATE_PER_HR)
#   scp -r <n8 reference>/{acts,decodes,scores} <pod>:/workspace/oracle16/n8/
#   ssh <pod> 'bash /workspace/oracle16/code/run_pod_redecode.sh preflight'   (no secret is printed; must say ALL OK)
#   once the boot log says READY:  ssh <pod> 'bash /workspace/oracle16/code/run_pod_redecode.sh start'
#   poll:  ssh <pod> 'tail -3 /workspace/oracle16/run.log; cat /workspace/oracle16/cost.txt'
#
# Phases (each leaves $W/<phase>.done; decode resumes from its JSONL): setup, decode (+ the early gate on its first
# GATE_READS real reads), score, compare. The Hub repo (in/hub.json) gets the whole stage ($W/hub) after the gate,
# every PUSH_EVERY_S during decode, after decode, score and compare, and once more on exit.
# EXIT, whatever the cause (success, failure, gate FAIL, the budget guard's TERM): push, then the pod deletes ITSELF
# with its own pod-scoped key (the DELETE and runpodctl fallbacks of src/infra/runpod.py `_DELETE_SELF`). After a
# failure it first waits GRACE_MIN minutes; `touch $W/hold` in that window keeps the pod up for a fix (and hands
# deletion back: the next `start` installs its own exit trap). The budget guard (a separate process, started by
# `start`) TERMs the run and then deletes the pod itself if the estimated spend reaches BUDGET_USD, hold or not.
set -euo pipefail
W=${W:-/workspace/oracle16}
SELF=$(readlink -f "$0")
N=${N:-16}
K=${K:-10}
MARKER=${MARKER:-"<|vision_pad|>"}
DECODE_BATCH=${DECODE_BATCH:-64}
RECON_TEMPLATE=${RECON_TEMPLATE:-"{phrase}"}
STEMS=${STEMS:-"rollouts_base rollouts_da rollouts_plain v5_trap_base v5_trap_da v5_trap_plain"}
EXAMPLES=${EXAMPLES:-"v5_base_verb_022 v5_da_verb_092"}
GATE_READS=${GATE_READS:-640}
PUSH_EVERY_S=${PUSH_EVERY_S:-900}
GRACE_MIN=${GRACE_MIN:-10}
BUDGET_USD=${BUDGET_USD:-4.50}
SUBJ_REV=6a9e13bd6fc8f0983b9b99948120bc37f49c13e9
REST=https://api.runpod.io/v2
PY=/workspace/vllmenv/bin/python

stamp() { echo "$(date -u +%H:%M:%S) == $*"; }

load_env() {
    # RunPod injects RUNPOD_API_KEY / RUNPOD_POD_ID (and runpod.py's LASR_POD_DEADLINE) into the container's PID 1;
    # an SSH session, and so anything started from one, does not inherit them.
    local kv
    while IFS= read -r -d '' kv; do
        case "$kv" in RUNPOD_API_KEY=*|RUNPOD_POD_ID=*|LASR_POD_DEADLINE=*) export "$kv" ;; esac
    done < /proc/1/environ
    if [ -f /root/.pod_env ]; then set -a; . /root/.pod_env; set +a; fi     # HF_TOKEN + HF_ORG (never echoed)
    [ -f $W/in/pod.env ] && { set -a; . $W/in/pod.env; set +a; }            # POD_START_EPOCH, RATE_PER_HR
    unset HUGGINGFACE_HUB_CACHE HF_HUB_CACHE
    export HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export PYTHONPATH=$W/code:/workspace/steer_extra PATH=/root/.local/bin:$PATH
    REPO=$($PY -c "import json; print(json.load(open('$W/in/hub.json'))['repo'])")
    DAY=$($PY -c "import json; print(json.load(open('$W/in/hub.json'))['date'])")      # the card's date_generated
}

cost_now() {   # estimated spend since the pod was created: uptime x the rate `runpod pods` reported
    awk -v s="$POD_START_EPOCH" -v r="$RATE_PER_HR" -v t="$(date +%s)" 'BEGIN { printf "%.2f", (t - s) / 3600 * r }'
}

self_delete() {   # = src/infra/runpod.py _DELETE_SELF: this pod only, with its own pod-scoped key; retried until gone
    stamp "self-delete of this pod"
    while :; do
        curl -sf -X DELETE -H "Authorization: Bearer $RUNPOD_API_KEY" "$REST/pods/$RUNPOD_POD_ID" >/dev/null && break
        runpodctl pod delete "$RUNPOD_POD_ID" >/dev/null 2>&1 && break
        runpodctl remove pod "$RUNPOD_POD_ID" >/dev/null 2>&1 && break
        echo "$(date -u +%H:%M:%S) self-delete attempt failed; retrying in 30s"
        sleep 30
    done
    stamp "self-delete accepted"
}

status() {   # run_status.json: phases so far, exit, cost; uploaded with every push
    $PY - "$W" "$1" "$(cost_now)" <<'EOF'
import json, sys, time
from pathlib import Path
w, state, cost = Path(sys.argv[1]), sys.argv[2], float(sys.argv[3])
ph = [l.split(" ", 1) for l in (w / "phases.log").read_text().splitlines()] if (w / "phases.log").exists() else []
gate = json.loads((w / "gate.json").read_text()) if (w / "gate.json").exists() else None
(w / "run_status.json").write_text(json.dumps({
    "state": state, "time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "estimated_cost_usd": cost,
    "phases": [{"epoch": int(e), "phase": p} for e, p in ph], "gate_pass": None if gate is None else gate["pass"],
    "budget_hit": (w / "budget.hit").exists(), "done": sorted(p.name for p in w.glob("*.done"))}, indent=1))
EOF
}

phase() { echo "$(date +%s) $*" >> $W/phases.log; stamp "$*"; }

push() {   # the whole stage, one commit; never fatal (the next push is a superset)
    local H=$W/hub
    mkdir -p $H/decodes $H/scores $H/summary $H/in $H/logs
    cp $W/in/README.md $H/README.md
    cp $W/in/plan.jsonl $H/in/plan.jsonl
    cp $W/decodes/* $H/decodes/ 2>/dev/null || true
    cp $W/scores/* $H/scores/ 2>/dev/null || true
    cp $W/summary/*.md $H/summary/ 2>/dev/null || true
    for f in gate.json run_status.json preflight.json; do [ -f $W/$f ] && cp $W/$f $H/$f; done
    for f in run.log guard.log push.log; do [ -f $W/$f ] && cp $W/$f $H/logs/$f; done
    if $PY $W/code/publish.py --mode pod-push --stage $H --repo "$REPO" --message "$1" >> $W/push.log 2>&1; then
        stamp "pushed ($1): $(tail -1 $W/push.log | cut -c1-200)"
    else
        stamp "PUSH FAILED ($1); see push.log"
    fi
}

preflight() {   # booleans and HTTP codes only: no value of any secret is printed
    load_env
    local api=false pod=false ctl=false hf=false get=none
    [ -n "${RUNPOD_API_KEY:-}" ] && api=true
    [ -n "${RUNPOD_POD_ID:-}" ] && pod=true
    command -v runpodctl >/dev/null 2>&1 && ctl=true
    [ "$api" = true ] && [ "$pod" = true ] && get=$(curl -s -o /dev/null -w '%{http_code}' \
        -H "Authorization: Bearer $RUNPOD_API_KEY" "$REST/pods/$RUNPOD_POD_ID" || echo err)
    [ -n "${HF_TOKEN:-}" ] && $PY -c "from huggingface_hub import HfApi; HfApi().whoami()" >/dev/null 2>&1 && hf=true
    local ws_env=false; [ -f /workspace/.env ] && ws_env=true
    local budget=false; [ -n "${POD_START_EPOCH:-}" ] && [ -n "${RATE_PER_HR:-}" ] && budget=true
    printf '{"RUNPOD_API_KEY_set": %s, "RUNPOD_POD_ID_set": %s, "runpodctl_on_path": %s, "GET_own_pod_http": "%s", "hf_token_valid": %s, "token_left_in_served_workspace": %s, "budget_inputs": %s, "repo": "%s"}\n' \
        $api $pod $ctl "$get" $hf $ws_env $budget "$REPO" | tee $W/preflight.json
    if [ $api = true ] && [ $pod = true ] && [ $hf = true ] && [ $ws_env = false ] && [ $budget = true ]; then
        echo "ALL OK (estimated spend so far \$$(cost_now))"
    else
        echo "PREFLIGHT FAILED"; return 1
    fi
}

finalize() {   # the EXIT trap of `run`
    local rc=$?
    trap - EXIT INT TERM HUP
    set +e
    kill $(jobs -p) 2>/dev/null
    phase "exit rc=$rc"
    status "exit rc=$rc"
    push "exit rc=$rc"
    if [ $rc != 0 ] && [ $rc != 3 ] && [ ! -f $W/budget.hit ]; then     # 3 = gate FAIL: a verdict, not a bug
        stamp "run failed (rc=$rc): waiting ${GRACE_MIN} min before self-delete; touch $W/hold to keep the pod"
        for _ in $(seq 1 $GRACE_MIN); do
            sleep 60
            if [ -f $W/hold ]; then stamp "HOLD: not deleting; the next start owns teardown"; return; fi
            [ -f $W/budget.hit ] && break
        done
    fi
    touch $W/finalized
    self_delete
}

guard() {   # separate process: the spend cap holds even while the run is held or stuck
    load_env
    stamp "budget guard: cap \$$BUDGET_USD at \$$RATE_PER_HR/h"
    while :; do
        local c; c=$(cost_now)
        echo "$(date -u +%H:%M:%S) estimated \$$c of \$$BUDGET_USD" > $W/cost.txt
        if awk -v c="$c" -v b="$BUDGET_USD" 'BEGIN { exit !(c >= b) }'; then
            stamp "BUDGET: \$$c >= \$$BUDGET_USD: stopping the run"
            touch $W/budget.hit
            [ -f $W/main.pid ] && kill -TERM -- -"$(cat $W/main.pid)" 2>/dev/null
            for _ in $(seq 1 90); do [ -f $W/finalized ] && break; sleep 10; done
            if [ ! -f $W/finalized ]; then
                stamp "the run did not finalize in 15 min: pushing and deleting from the guard"
                status "budget stop (guard)"; push "budget stop (guard)"; touch $W/finalized; self_delete
            fi
            return
        fi
        [ -f $W/finalized ] && { stamp "run finalized; guard exits"; return; }
        sleep 60
    done
}

case "${1:-}" in
    start)
        mkdir -p $W
        rm -f $W/hold $W/finalized
        if ! { [ -f $W/guard.pid ] && kill -0 "$(cat $W/guard.pid)" 2>/dev/null; }; then
            setsid nohup bash "$SELF" guard >> $W/guard.log 2>&1 </dev/null &
            echo $! > $W/guard.pid
        fi
        setsid nohup bash "$SELF" run >> $W/run.log 2>&1 </dev/null &
        echo $! > $W/main.pid
        echo "started run pid $(cat $W/main.pid) -> $W/run.log; guard pid $(cat $W/guard.pid) -> $W/guard.log"
        exit 0 ;;
    preflight) preflight; exit $? ;;
    guard) guard; exit 0 ;;
    run) ;;
    *) echo "usage: $0 start|preflight|guard|run"; exit 2 ;;
esac

# ------------------------------------------------------------------------------------------------ run
load_env
for s in $STEMS; do [ -f $W/acts/$s.npy ] && [ -f $W/acts/${s}_meta.jsonl ] || { echo "missing $W/acts/$s"; exit 1; }; done
for f in in/plan.jsonl in/README.md in/hub.json in/pod.env n8/decodes n8/scores n8/acts; do
    [ -e $W/$f ] || { echo "missing $W/$f"; exit 1; }
done
trap finalize EXIT
trap 'exit 143' TERM INT HUP
phase "run start (N=$N K=$K; repo $REPO; estimated spend so far \$$(cost_now))"
rel_get() {
    $PY - "$@" <<'EOF'
import sys
from huggingface_hub import snapshot_download
print(snapshot_download("ceselder/oracle-lens-qwen3.6-27b", revision="b077a35ad29a59a922d90b291183f773b58f5d32",
                        allow_patterns=sys.argv[1:]))
EOF
}
mkdir -p $W/decodes $W/scores $W/summary
SLUG_FILE=$W/decodes/decodes_$(echo "$MARKER" | sed -E 's/[^A-Za-z0-9]+/_/g; s/^_+|_+$//g')__last.jsonl

if [ ! -f $W/setup.done ]; then
    phase setup
    if [ ! -d /workspace/steer_extra/fla ]; then        # the N=8 run's overlay (run_pod.sh), same pins
        (cd /workspace && uv pip install --no-config --no-deps --python $PY --target /workspace/steer_extra \
            peft==0.20.0 accelerate==1.14.0 flash-linear-attention==0.5.2 fla-core==0.5.2)
    fi
    rel_get "README.md" "whitening/*" "oracle_lens_model/*.json" "oracle_lens_model/*.jinja" >/dev/null
    touch $W/setup.done
fi
( rel_get "reconstructor/*" > $W/dl_recon.log 2>&1 && $PY -c "
from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3.6-27B', revision='$SUBJ_REV')" \
    >> $W/dl_recon.log 2>&1 && touch $W/dl_recon.done ) &
DL2=$!
SNAP=$(rel_get "oracle_lens_model/*" "whitening/*" | tail -1)

if [ ! -f $W/decode.done ]; then
    phase "decode N=$N K=$K marker $MARKER"
    nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
    HF_HUB_OFFLINE=1 $PY $W/code/decode.py --acts $W/acts --files $STEMS --oracle $SNAP/oracle_lens_model \
        --whitening $SNAP/whitening --out $W/decodes --marker "$MARKER" --marker-sub last --n $N --k $K \
        --plan-in $W/in/plan.jsonl --batch $DECODE_BATCH &
    DEC=$!
    last_push=$(date +%s)
    while kill -0 $DEC 2>/dev/null; do
        sleep 30
        if [ ! -f $W/gate.json ] && [ -f "$SLUG_FILE" ]; then
            set +e
            $PY $W/code/compare_n.py --gate-check --a $W/n8 --b-decodes "$SLUG_FILE" --min-real $GATE_READS \
                --out $W/gate.json --keywords $W/code/keywords.yaml
            g=$?
            set -e
            if [ $g = 3 ]; then
                phase "GATE FAIL: stopping the decode"
                kill $DEC 2>/dev/null || true
                wait $DEC 2>/dev/null || true
                { echo "# Oracle lens N=$N vs N=8: stopped at the early format gate"; echo;
                  $PY -c "import json, sys; sys.path.insert(0, '$W/code'); import compare_n as c; print(c.gate_lines(json.load(open('$W/gate.json')))[0])"
                  echo; echo "The oracle does not produce $N-token phrases in the required format, so the comparison was not run."
                } > $W/summary/${DAY}_n16_vs_n8_summary.md
                status "gate FAIL"
                exit 3
            elif [ $g = 0 ]; then
                phase "gate PASS"; status "decoding"; push "gate passed"; last_push=$(date +%s)
            fi
        fi
        if [ $(( $(date +%s) - last_push )) -ge $PUSH_EVERY_S ]; then
            status "decoding"; push "decode checkpoint"; last_push=$(date +%s)
        fi
    done
    wait $DEC
    [ -f $W/gate.json ] || { echo "decode ended before the gate could be read"; exit 1; }
    touch $W/decode.done
    status "decoded"; push "decode done"
fi

wait $DL2 || { echo "reconstructor/subject download failed: $W/dl_recon.log"; exit 1; }
RSNAP=$(rel_get "oracle_lens_model/*.json" "whitening/*" "reconstructor/*" | tail -1)
if [ ! -f $W/score.done ]; then
    phase score
    HF_HUB_OFFLINE=1 $PY $W/code/score.py --acts $W/acts --decodes "$SLUG_FILE" --release "$RSNAP" \
        --out $W/scores --recon-template "$RECON_TEMPLATE"
    touch $W/score.done
    status "scored"; push "score done"
fi

if [ ! -f $W/compare.done ]; then
    phase compare
    $PY $W/code/compare_n.py --a $W/n8 --b $W --gate $W/gate.json --examples $EXAMPLES \
        --keywords $W/code/keywords.yaml --out $W/summary/${DAY}_n16_vs_n8_summary.md
    touch $W/compare.done
fi
phase ALL_DONE
status "ALL_DONE"
exit 0
