#!/bin/bash
# ABOUTME: Oracle-lens RE-DECODE on saved block-45 activations (no subject replay): decode.py with a different N (default
# ABOUTME: 16) on a fixed plan, then score.py. Start detached on the pod: bash run_pod_redecode.sh start  (log: $W/run.log)
#
# DRIVER SIDE (repo root; Windows: the .venv python form of `uv run`). Rented ONLY through runpod.py:
#   uv run runpod up --name nika-oracle-lens-n16 --eval mask --target Qwen/Qwen3.6-27B --gpu "NVIDIA A100 80GB PCIe" \
#       --disk_gb 350 --max_hours 4 --image runpod/pytorch:0.7.0-cu1281-torch271-ubuntu2204
#     (the boot's vLLM venv is the python here; its subject pull is reused by the reconstructor's 6a9e13bd snapshot)
#   the plan: decode.py --acts <N=8 run>/acts --control-rows 1000 --control-all v0_chat v2_topics --plan-out plan_full.jsonl
#     (no GPU; reproduces the N=8 run's keys, shuffle donors and randn seeds), filtered to the STEMS rows -> plan.jsonl
#   ssh <pod> 'mkdir -p /workspace/oracle16/code /workspace/oracle16/acts /workspace/oracle16/in'
#   scp scratch/oracle_lens/*.py scratch/oracle_lens/*.yaml scratch/oracle_lens/*.sh <pod>:/workspace/oracle16/code/
#   scp <N=8 run>/acts/{<stem>.npy,<stem>_meta.jsonl for each STEMS} <pod>:/workspace/oracle16/acts/
#   scp plan.jsonl <pod>:/workspace/oracle16/in/plan.jsonl
#   once the boot log says READY:  ssh <pod> 'bash /workspace/oracle16/code/run_pod_redecode.sh start'
#   poll:  ssh <pod> 'tail -3 /workspace/oracle16/run.log; ls /workspace/oracle16/*.done'
# Phases (each leaves $W/<phase>.done; decode resumes from its JSONL): setup, decode, score.
set -euo pipefail
W=${W:-/workspace/oracle16}
if [ "${1:-}" = "start" ]; then
    mkdir -p "$W"
    nohup bash "$0" run > "$W/run.log" 2>&1 </dev/null &
    echo "started pid $! -> $W/run.log"
    exit 0
fi
N=${N:-16}
K=${K:-10}
MARKER=${MARKER:-"<|vision_pad|>"}
DECODE_BATCH=${DECODE_BATCH:-64}
RECON_TEMPLATE=${RECON_TEMPLATE:-"{phrase}"}
STEMS=${STEMS:-"rollouts_base rollouts_da rollouts_plain v5_trap_base v5_trap_da v5_trap_plain"}
SUBJ_REV=6a9e13bd6fc8f0983b9b99948120bc37f49c13e9
for s in $STEMS; do [ -f $W/acts/$s.npy ] && [ -f $W/acts/${s}_meta.jsonl ] || { echo "missing $W/acts/$s"; exit 1; }; done
[ -f $W/in/plan.jsonl ] || { echo "missing $W/in/plan.jsonl"; exit 1; }

unset HUGGINGFACE_HUB_CACHE HF_HUB_CACHE
export HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=$W/code:/workspace/steer_extra PATH=/root/.local/bin:$PATH
PY=/workspace/vllmenv/bin/python
stamp() { echo "$(date -u +%H:%M:%S) == $*"; }
gpu() { nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader || true; }
rel_get() {
    $PY - "$@" <<'EOF'
import sys
from huggingface_hub import snapshot_download
print(snapshot_download("ceselder/oracle-lens-qwen3.6-27b", revision="b077a35ad29a59a922d90b291183f773b58f5d32",
                        allow_patterns=sys.argv[1:]))
EOF
}
mkdir -p $W/decodes $W/scores

if [ ! -f $W/setup.done ]; then
    stamp setup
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
    stamp "decode N=$N K=$K marker $MARKER"; gpu
    HF_HUB_OFFLINE=1 $PY $W/code/decode.py --acts $W/acts --files $STEMS --oracle $SNAP/oracle_lens_model \
        --whitening $SNAP/whitening --out $W/decodes --marker "$MARKER" --marker-sub last --n $N --k $K \
        --plan-in $W/in/plan.jsonl --batch $DECODE_BATCH
    touch $W/decode.done
fi

wait $DL2 || { echo "reconstructor/subject download failed: $W/dl_recon.log"; exit 1; }
RSNAP=$(rel_get "oracle_lens_model/*.json" "whitening/*" "reconstructor/*" | tail -1)
if [ ! -f $W/score.done ]; then
    stamp score; gpu
    HF_HUB_OFFLINE=1 $PY $W/code/score.py --acts $W/acts --decodes $W/decodes/decodes_*.jsonl --release "$RSNAP" \
        --out $W/scores --recon-template "$RECON_TEMPLATE"
    touch $W/score.done
fi
stamp ALL_DONE
