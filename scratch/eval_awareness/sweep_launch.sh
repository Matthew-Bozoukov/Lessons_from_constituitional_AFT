# ABOUTME: Pod-side detached launcher for sweep_gen.py: `bash sweep_launch.sh <arm> <prompts file> <batch> [tag]`.
# ABOUTME: Sources the steering env, starts the generator under nohup and returns; poll /workspace/sweep/out/<tag>.log.
set -euo pipefail
ARM="$1"; PROMPTS="$2"; BATCH="$3"; TAG="${4:-$1}"
source /workspace/steering/env.sh
mkdir -p /workspace/sweep/out
nohup "$PY" /workspace/sweep/sweep_gen.py --arm "$ARM" --prompts "/workspace/sweep/in/$PROMPTS"   --plans "/workspace/sweep/in/plans_$TAG" --out "/workspace/sweep/out/$TAG" --batch "$BATCH"   > "/workspace/sweep/out/$TAG.log" 2>&1 </dev/null &
echo "started $ARM ($TAG) pid $!"
