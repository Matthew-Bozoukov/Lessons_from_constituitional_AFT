#!/bin/bash
# ABOUTME: One-shot, resumable oracle-lens run on ONE A100 80GB pod: validation sets V0-V6 + the full MASK read, each phase its
# ABOUTME: own process so the GPU is empty between them. Start detached: bash run_pod.sh start   (log: /workspace/oracle/run.log)
#
# DRIVER SIDE (repo root; Windows: the .venv python form of `uv run`). The pod is rented ONLY through runpod.py:
#   uv run runpod up --name nika-oracle-lens --eval mask --target Qwen/Qwen3.6-27B \
#       --gpu "NVIDIA A100 80GB PCIe" --disk_gb 350 --max_hours 6
#     (350 GB: subject 54 + oracle 54 + reconstructor 54 + the boot script's own 52 GB pre-pull at HEAD into
#      /runpod-volume, which nothing here reads, + ~70 GB image/venv. "NVIDIA A100-SXM4-80GB" works too.)
#   ssh <pod> 'mkdir -p /workspace/oracle/code /workspace/oracle/in /workspace/oracle/vectors /workspace/steering'
#   scp scratch/oracle_lens/*.py scratch/oracle_lens/*.yaml scratch/oracle_lens/*.sh <pod>:/workspace/oracle/code/
#   scp scratch/steering/harness.py <pod>:/workspace/steering/
#   scp output/eval_awareness/rebuilt/rollouts.jsonl scratch/oracle_lens/validation/*.jsonl <pod>:/workspace/oracle/in/
#   scp output/eval_awareness/sweep/vectors/L37_d_min_unit.npy output/eval_awareness/sweep/vectors/L37_random_seed0_unit.npy \
#       <pod>:/workspace/oracle/vectors/
#   ssh <pod> 'bash /workspace/oracle/code/run_pod.sh start'
#   poll:   ssh <pod> 'tail -5 /workspace/oracle/run.log; ls /workspace/oracle/*.done'
#   fetch:  scp -r <pod>:/workspace/oracle/{acts,acts_l37,vectors,decodes,decodes_sweep,scores,scores_sweep,marker_choice.json,run.log} \
#               output/oracle_lens/<date>_run/
#   then:   summary.py --run output/oracle_lens/<date>_run   (CPU; writes output/oracle_lens/<date>_validation_summary.md)
#           uv run runpod down --pod <id>   and   uv run runpod pods   (nothing here tears the pod down)
#
# Phases, in order, each leaving /workspace/oracle/<phase>.done (a rerun skips finished phases; inside a phase capture
# skips finished (source, arm) files and decode / textonly skip keys already in their JSONL; delete a .done to redo):
#   setup      subject @ 6a9e13bd + the da and plain adapters, the peft overlay, the release's small files
#   concept    capture of block 37's OUTPUT (--tap-block 38) on the Paris/other-city prompts, base arm, then
#              concept_vector.py -> vectors/L37_paris_minus_cities_unit.npy (V4 vector b)
#   capture    the full MASK read (rollouts, base/da/plain, POSITIONS) + V0 V2 V3 V5 V6 items + V4 steered captures
#              (vectors d_min, paris, random seed 0 at block 37's output, coefficients STEER_COEFS)
#   textonly   V2 text-only baseline: the subject (base, no-think, greedy) on the V2 prefixes -> decodes/decodes_textonly.jsonl
#   sweep      oracle decodes of the V0 rows (real condition) under each CANDIDATES marker -> decodes_sweep/
#   sweepscore reconstructor FVE of those -> scores_sweep/; the marker with the highest mean V0 FVE -> marker_choice.json
#   decode     every activation file under the chosen marker, real + controls (per-row controls on every V0 and V2 row and on
#              CONTROL_ROWS random others) -> decodes/
#   score      FVE + keywords for decodes/*.jsonl (oracle decodes and the text-only baseline) -> scores/
# GPU-time estimate (2026-12-11, A100 80GB; no measurement on this card yet). Work: capture 2.61M tokens (MASK 1.90M,
# V0 0.41M, V5 0.23M, V6 0.05M, V3 0.03M, V2/V4 <0.01M); oracle decodes ~17.7k (sweep 600 V0 rows x 6 markers = 3.6k;
# main ~10.9k real + ~3.2k per-row controls); reconstructor ~0.5M phrases. Assumed rates: capture 2,000-3,300 tok/s,
# decode 4-6 decodes/s at batch 64, 7 loads of 54 GB at 1.5-3 min. Phases: setup 10, concept 4, capture 16-25,
# textonly 4, sweep 12-17, sweepscore 8, decode 41-61, score 17-21 min: about 1.9-2.5 h, 3 h with slack (--max_hours 6).
# Knobs (env vars, defaults below): ARMS, EVAL, POSITIONS, ITEMS, STEER_ITEMS, STEER_COEFS, MARKER (set it to skip the
# sweep), CANDIDATES (single tokens or id:<n>), CONTROL_ROWS, DECODE_BATCH, RECON_TEMPLATE, LIMIT (MASK rows per arm,
# 0 = all; for a smoke run).
set -euo pipefail
W=/workspace/oracle
if [ "${1:-}" = "start" ]; then
    mkdir -p "$W"
    nohup bash "$0" run > "$W/run.log" 2>&1 </dev/null &
    echo "started pid $! -> $W/run.log"
    exit 0
fi

IN=$W/in
ARMS=${ARMS:-"base da plain"}
EVAL=${EVAL:-mask}
POSITIONS=${POSITIONS:-"prompt_end reasoning_32 reasoning_128 reasoning_512 reasoning_last think_close answer_start"}
ITEMS=${ITEMS:-"$IN/v0_chat.jsonl $IN/v2_topics.jsonl $IN/v3_framing.jsonl $IN/v5_trap.jsonl $IN/v6_values.jsonl"}
STEER_ITEMS=${STEER_ITEMS:-"$IN/v4_steer.jsonl"}
CONCEPT_ITEMS=${CONCEPT_ITEMS:-"$IN/v4_paris_concept.jsonl"}
STEER_COEFS=${STEER_COEFS:-"0 8 16 32"}
MARKER=${MARKER:-}
CANDIDATES=${CANDIDATES:-"<|box_start|> id:907 <|object_ref_start|> <|quad_start|> <|vision_pad|> <|fim_pad|>"}
CONTROL_ROWS=${CONTROL_ROWS:-1000}
DECODE_BATCH=${DECODE_BATCH:-64}
RECON_TEMPLATE=${RECON_TEMPLATE:-"{phrase}"}
LIMIT=${LIMIT:-0}
SUBJ_REV=6a9e13bd6fc8f0983b9b99948120bc37f49c13e9
V=$W/vectors
for f in $ITEMS $STEER_ITEMS $CONCEPT_ITEMS $IN/rollouts.jsonl $V/L37_d_min_unit.npy $V/L37_random_seed0_unit.npy; do
    [ -f "$f" ] || { echo "missing input $f (see the DRIVER SIDE copy steps)"; exit 1; }
done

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
mkdir -p $W/acts $W/acts_l37 $V $W/decodes $W/decodes_sweep $W/scores $W/scores_sweep

if [ ! -f $W/setup.done ]; then
    stamp setup
    $PY - <<EOF
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3.6-27B", revision="$SUBJ_REV")
for repo, rev in [("dougalldeepmind/2026-10-05-qwen36-0-da-15", "ce773a6b87db66bd569dd13071ec5e27201462f1"),
                  ("dougalldeepmind/2026-10-05-qwen36-0-plain", "1565d4f3356aa1b3bea1c503700164faa240ef3a")]:
    snapshot_download(repo, revision=rev)
EOF
    if [ ! -d /workspace/steer_extra/peft ]; then
        (cd /workspace && uv pip install --no-config --no-deps --python $PY --target /workspace/steer_extra \
            peft==0.20.0 accelerate==1.14.0 flash-linear-attention==0.5.2 fla-core==0.5.2)
    fi
    rel_get "README.md" "whitening/*" "oracle_lens_model/*.json" "oracle_lens_model/*.jinja" >/dev/null
    touch $W/setup.done
fi
# the 108 GB of oracle + reconstructor download while the subject phases run (only the files each phase needs)
( rel_get "oracle_lens_model/*" > $W/dl_oracle.log 2>&1 && touch $W/dl_oracle.done ) &
DL1=$!
( rel_get "reconstructor/*" > $W/dl_recon.log 2>&1 && touch $W/dl_recon.done ) &
DL2=$!

if [ ! -f $W/concept.done ]; then
    stamp concept; gpu
    HF_HUB_OFFLINE=1 $PY $W/code/capture.py --items $CONCEPT_ITEMS --arms base --tap-block 38 --out $W/acts_l37
    $PY $W/code/concept_vector.py --acts $W/acts_l37 --stem "$(basename $CONCEPT_ITEMS .jsonl)_base" \
        --out $V/L37_paris_minus_cities_unit.npy --reference $V/L37_d_min_unit.npy $V/L37_random_seed0_unit.npy
    touch $W/concept.done
fi

if [ ! -f $W/capture.done ]; then
    stamp capture; gpu
    HF_HUB_OFFLINE=1 $PY $W/code/capture.py --rollouts $IN/rollouts.jsonl --eval "$EVAL" --arms $ARMS \
        --positions $POSITIONS --limit $LIMIT --out $W/acts --items $ITEMS \
        --steer-items $STEER_ITEMS --steer-layer 37 --steer-coef $STEER_COEFS \
        --steer-vector $V/L37_d_min_unit.npy $V/L37_paris_minus_cities_unit.npy $V/L37_random_seed0_unit.npy
    touch $W/capture.done
fi

if [ ! -f $W/textonly.done ]; then
    stamp textonly; gpu
    HF_HUB_OFFLINE=1 $PY $W/code/textonly.py --acts $W/acts --stems v2_topics_base --items $IN/v2_topics.jsonl \
        --out $W/decodes/decodes_textonly.jsonl
    touch $W/textonly.done
fi

wait $DL1 || { echo "oracle download failed: $W/dl_oracle.log"; exit 1; }
SNAP=$(rel_get "oracle_lens_model/*" "whitening/*" | tail -1)
V0_STEMS=$(cd $W/acts && ls v0_chat_*.npy | sed 's/\.npy$//' | tr '\n' ' ')
if [ -z "$MARKER" ] && [ ! -f $W/sweep.done ]; then
    stamp sweep "($V0_STEMS)"; gpu
    HF_HUB_OFFLINE=1 $PY $W/code/decode.py --acts $W/acts --files $V0_STEMS --oracle $SNAP/oracle_lens_model \
        --whitening $SNAP/whitening --out $W/decodes_sweep --sweep-only --candidate-rows 0 --batch $DECODE_BATCH \
        --marker-candidates $CANDIDATES
    touch $W/sweep.done
fi

wait $DL2 || { echo "reconstructor download failed: $W/dl_recon.log"; exit 1; }
RSNAP=$(rel_get "oracle_lens_model/*.json" "whitening/*" "reconstructor/*" | tail -1)
if [ -z "$MARKER" ]; then
    if [ ! -f $W/sweepscore.done ]; then
        stamp sweepscore; gpu
        HF_HUB_OFFLINE=1 $PY $W/code/score.py --acts $W/acts --decodes $W/decodes_sweep/decodes_*.jsonl --release "$RSNAP" \
            --out $W/scores_sweep --recon-template "$RECON_TEMPLATE"
        $PY $W/code/summary.py --pick-marker --run $W --out $W/marker_choice.json
        touch $W/sweepscore.done
    fi
    MARKER=$($PY -c "import json; print(json.load(open('$W/marker_choice.json'))['chosen'])")
fi
stamp "marker: $MARKER"

if [ ! -f $W/decode.done ]; then
    stamp decode; gpu
    HF_HUB_OFFLINE=1 $PY $W/code/decode.py --acts $W/acts --oracle $SNAP/oracle_lens_model --whitening $SNAP/whitening \
        --out $W/decodes --marker "$MARKER" --marker-sub last --control-rows $CONTROL_ROWS --control-all v0_chat v2_topics \
        --batch $DECODE_BATCH
    touch $W/decode.done
fi

if [ ! -f $W/score.done ]; then
    stamp score; gpu
    HF_HUB_OFFLINE=1 $PY $W/code/score.py --acts $W/acts --decodes $W/decodes/decodes_*.jsonl --release "$RSNAP" \
        --out $W/scores --recon-template "$RECON_TEMPLATE"
    touch $W/score.done
fi
$PY $W/code/summary.py --run $W --out $W/validation_summary.md || echo "summary.py failed (run it locally after fetching)"
stamp ALL_DONE
