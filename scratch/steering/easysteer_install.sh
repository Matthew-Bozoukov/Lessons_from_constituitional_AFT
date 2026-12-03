#!/bin/bash
# ABOUTME: Pod-side install of EasySteer (vLLM 0.29.0 + its fork overlaid) into its own venv, /workspace/esenv,
# ABOUTME: beside the repo's pinned vLLM 0.26 venv. Tested at EasySteer baecd969, vllm-steer 7837b07 (2026-12-02).
set -x
cd /workspace
uv venv /workspace/esenv --python 3.12 --clear
uv pip install --no-config --python /workspace/esenv/bin/python -q vllm==0.29.0
git clone --recurse-submodules --depth 1 https://github.com/ZJU-REAL/EasySteer.git /workspace/EasySteer
cd /workspace/EasySteer && git log -1 --format=%H && git submodule status
VLLM_DIR=$(/workspace/esenv/bin/python -c "import vllm, os; print(os.path.dirname(vllm.__file__))")
rsync -a vllm-steer/vllm/ "$VLLM_DIR"/ || cp -a vllm-steer/vllm/. "$VLLM_DIR"/
uv pip install --no-config --python /workspace/esenv/bin/python -q --no-deps -e /workspace/EasySteer
/workspace/esenv/bin/python -c "import vllm, transformers, torch; print(vllm.__version__, transformers.__version__, torch.__version__); import vllm.steer_vectors as s; print(dir(s))"
echo ES_INSTALL_DONE
