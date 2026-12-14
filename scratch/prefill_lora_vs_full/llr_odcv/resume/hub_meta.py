# ABOUTME: Prints metadata/run_meta.json (config, target and base revisions, mode, vLLM version) and the rollout count of ODCV eval
# ABOUTME: runs on the Hub. Usage: uv run python -m scratch.prefill_lora_vs_full.llr_odcv.resume.hub_meta <repo name>...
import os, json, sys
from dotenv import load_dotenv; load_dotenv(".env")
from huggingface_hub import HfApi, hf_hub_download
api = HfApi(token=os.environ["HF_TOKEN"])
for s in sys.argv[1:]:
    rid = f"dougalldeepmind/{s}"
    info = api.dataset_info(rid)
    files = [f.rfilename for f in info.siblings]
    n_roll = sum(f.endswith("messages_record.txt") for f in files)
    p = hf_hub_download(rid, "metadata/run_meta.json", repo_type="dataset", token=os.environ["HF_TOKEN"], revision=info.sha)
    m = json.load(open(p))
    print("==", s, info.sha[:8], "rollouts", n_roll, "files", len(files))
    def show(d, pre=""):
        for k, v in d.items():
            if isinstance(v, dict) and len(json.dumps(v)) > 200:
                (show(v, pre + k + ".") if k != "packages" else print("  ", pre+"packages.vllm =", v.get("vllm")))
            else:
                t = json.dumps(v)
                print("  ", pre + k, "=", t[:300])
    show(m)
