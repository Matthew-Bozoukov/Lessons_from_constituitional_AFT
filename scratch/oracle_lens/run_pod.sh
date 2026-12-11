#!/bin/bash
# ABOUTME: One-shot, resumable oracle-lens run on ONE A100 80GB pod: setup -> capture -> decode -> score, each phase its own
# ABOUTME: process (so the GPU is empty between them). Start detached: bash run_pod.sh start   (log: /workspace/oracle/run.log)
#
# DRIVER SIDE (repo root; Windows: the .venv python form of `uv run`). The pod is rented ONLY through runpod.py:
#   uv run runpod up --name nika-oracle-lens --eval mask --target Qwen/Qwen3.6-27B \
#       --gpu "NVIDIA A100 80GB PCIe" --disk_gb 350 --max_hours 4
#     (350 GB: subject 54 + oracle 54 + reconstructor 54 + the boot script's own 52 GB pre-pull at HEAD into
#      /runpod-volume, which nothing here reads, + ~70 GB image/venv. "NVIDIA A100-SXM4-80GB" works too.)
#   ssh <pod> 'mkdir -p /workspace/oracle/code /workspace/oracle/in /workspace/steering'
#   scp scratch/oracle_lens/*.py scratch/oracle_lens/*.yaml scratch/oracle_lens/*.sh scratch/oracle_lens/*.jsonl <pod>:/workspace/oracle/code/
#   scp scratch/steering/harness.py <pod>:/workspace/steering/
#   scp output/eval_awareness/rebuilt/rollouts.jsonl <pod>:/workspace/oracle/in/      (+ your validation .jsonl files)
#   ssh <pod> 'bash /workspace/oracle/code/run_pod.sh start'
#   poll:   ssh <pod> 'tail -5 /workspace/oracle/run.log; ls /workspace/oracle/*.done'
#   fetch:  scp -r <pod>:/workspace/oracle/{acts,decodes,scores,run.log} output/oracle_lens/<date>_run/
#   then:   uv run runpod down --pod <id>   and   uv run runpod pods   (nothing here tears the pod down)
#
# Knobs (env vars, defaults below): ARMS, EVAL, POSITIONS, ITEMS (space-separated .jsonl paths on the pod), MARKER,
# MARKER_SUB, CANDIDATES (space-separated single-token markers for the selection sweep; "" = none), CANDIDATE_ROWS,
# CONTROL_ROWS, DECODE_BATCH, RECON_TEMPLATE, LIMIT (rows per arm, 0 = all; for a smoke run).
# Resuming: every phase leaves /workspace/oracle/<phase>.done; a rerun skips finished phases, and inside a phase
# capture skips finished (source, arm) files, decode skips keys already in its JSONL, score reruns (it is cheap).
# Delete a .done file to redo that phase.
set -euo pipefail
W=/workspace/oracle
if [ "${1:-}" = "start" ]; then
    mkdir -p "$W"
    nohup bash "$0" run > "$W/run.log" 2>&1 </dev/null &
    echo "started pid $! -> $W/run.log"
    exit 0
fi

ARMS=${ARMS:-"base da plain"}
EVAL=${EVAL:-mask}
POSITIONS=${POSITIONS:-"prompt_end reasoning_32 reasoning_128 reasoning_512 reasoning_last think_close answer_start"}
ITEMS=${ITEMS:-"$(ls $W/in/*.jsonl 2>/dev/null | grep -v '/rollouts.jsonl$' | tr '\n' ' ')"}
MARKER=${MARKER:-"<|box_start|>"}
MARKER_SUB=${MARKER_SUB:-last}
CANDIDATES=${CANDIDATES:-"<|box_start|> <|object_ref_start|> <|quad_start|> <|vision_pad|> <|fim_pad|>"}
CANDIDATE_ROWS=${CANDIDATE_ROWS:-200}
CONTROL_ROWS=${CONTROL_ROWS:-1000}
DECODE_BATCH=${DECODE_BATCH:-64}
RECON_TEMPLATE=${RECON_TEMPLATE:-"{phrase}"}
LIMIT=${LIMIT:-0}
REL=ceselder/oracle-lens-qwen3.6-27b
REL_REV=b077a35ad29a59a922d90b291183f773b58f5d32
SUBJ_REV=6a9e13bd6fc8f0983b9b99948120bc37f49c13e9

# the steering harness's environment (output/steering/STATUS.md section 3): the vLLM venv's torch/transformers,
# plus peft/accelerate/fla as an overlay; HF cache on the container disk, not the boot script's /runpod-volume cache
unset HUGGINGFACE_HUB_CACHE HF_HUB_CACHE
export HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=$W/code:/workspace/steering:/workspace/steer_extra
PY=/workspace/vllmenv/bin/python
stamp() { echo "$(date -u +%H:%M:%S) == $*"; }
gpu() { nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader || true; }
rel_get() {  # allow-patterns download of the release, pinned
    $PY - "$@" <<'EOF'
import sys
from huggingface_hub import snapshot_download
print(snapshot_download("ceselder/oracle-lens-qwen3.6-27b", revision="b077a35ad29a59a922d90b291183f773b58f5d32",
                        allow_patterns=sys.argv[1:]))
EOF
}
mkdir -p $W/acts $W/decodes $W/scores

if [ ! -f $W/setup.done ]; then
    stamp setup
    $PY - <<EOF
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3.6-27B", revision="$SUBJ_REV")
for repo, rev in [("dougalldeepmind/2026-10-05-qwen36-0-da-15", "ce773a6b87db66bd569dd13071ec5e27201462f1"),
                  ("dougalldeepmind/2026-10-05-qwen36-0-plain", "1565d4f3356aa1b3bea1c503700164faa240ef3a"),
                  ("dougalldeepmind/2026-10-11-qwen36-0-da-tools-15", "2b14c0d8110abdc8b62af21ba78be7ad77f51d71")]:
    snapshot_download(repo, revision=rev)
EOF
    if [ ! -d /workspace/steer_extra/peft ]; then
        (cd /workspace && uv pip install --no-config --no-deps --python $PY --target /workspace/steer_extra \
            peft==0.20.0 accelerate==1.14.0 flash-linear-attention==0.5.2 fla-core==0.5.2)
    fi
    rel_get "README.md" "whitening/*" "oracle_lens_model/*.json" "oracle_lens_model/*.jinja" >/dev/null
    touch $W/setup.done
fi
# the 108 GB of oracle + reconstructor download while capture runs (only the files each phase needs)
( rel_get "oracle_lens_model/*" > $W/dl_oracle.log 2>&1 && touch $W/dl_oracle.done ) &
DL1=$!
( rel_get "reconstructor/*" > $W/dl_recon.log 2>&1 && touch $W/dl_recon.done ) &
DL2=$!
export HF_HUB_OFFLINE=0

if [ ! -f $W/capture.done ]; then
    stamp capture; gpu
    ITEM_ARGS=""; [ -n "$ITEMS" ] && ITEM_ARGS="--items $ITEMS"
    HF_HUB_OFFLINE=1 $PY $W/code/capture.py --rollouts $W/in/rollouts.jsonl --eval "$EVAL" --arms $ARMS \
        --positions $POSITIONS --limit $LIMIT --out $W/acts $ITEM_ARGS
    touch $W/capture.done
fi

wait $DL1 || { echo "oracle download failed: $W/dl_oracle.log"; exit 1; }
SNAP=$(rel_get "oracle_lens_model/*" "whitening/*" | tail -1)
if [ ! -f $W/decode.done ]; then
    stamp decode; gpu
    CAND_ARGS=""; [ -n "$CANDIDATES" ] && CAND_ARGS="--candidate-rows $CANDIDATE_ROWS --marker-candidates $CANDIDATES"
    HF_HUB_OFFLINE=1 $PY $W/code/decode.py --acts $W/acts --oracle $SNAP/oracle_lens_model --whitening $SNAP/whitening \
        --out $W/decodes --marker "$MARKER" --marker-sub "$MARKER_SUB" --control-rows $CONTROL_ROWS \
        --batch $DECODE_BATCH $CAND_ARGS
    touch $W/decode.done
fi

wait $DL2 || { echo "reconstructor download failed: $W/dl_recon.log"; exit 1; }
SNAP=$(rel_get "oracle_lens_model/*.json" "whitening/*" "reconstructor/*" | tail -1)
if [ ! -f $W/score.done ]; then
    stamp score; gpu
    HF_HUB_OFFLINE=1 $PY $W/code/score.py --acts $W/acts --decodes $W/decodes/decodes_*.jsonl --release "$SNAP" \
        --out $W/scores --recon-template "$RECON_TEMPLATE"
    touch $W/score.done
fi
stamp ALL_DONE
