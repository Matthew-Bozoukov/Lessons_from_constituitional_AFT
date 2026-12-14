# ABOUTME: Prints the revision, mode, preamble and sampling fields of a published eval run's metadata/run_meta.json, to check a base run before using it.
# ABOUTME: Read-only. Run: uv run python scratch/style_classifier/run_meta.py <repo> [<repo> ...]
import os, json, sys
from dotenv import load_dotenv
load_dotenv(".env")
from huggingface_hub import HfApi, hf_hub_download
api = HfApi(token=os.environ["HF_TOKEN"])
org = "dougalldeepmind"
for repo in sys.argv[1:]:
    info = api.dataset_info(f"{org}/{repo}")
    files = [s.rfilename for s in info.siblings]
    print("==", repo, info.sha[:8], len(files), "files; private", info.private)
    print("   top:", sorted({f.split("/")[0] + ("/" + f.split("/")[1] if f.count("/") else "") for f in files})[:25])
    try:
        m = json.load(open(hf_hub_download(f"{org}/{repo}", "metadata/run_meta.json", repo_type="dataset", token=os.environ["HF_TOKEN"])))
        def show(d, pre=""):
            for k, v in d.items():
                if isinstance(v, dict) and len(json.dumps(v)) > 300:
                    show(v, pre + k + ".")
                else:
                    s = json.dumps(v)
                    if any(x in (pre + k).lower() for x in ("revision", "mode", "preamble", "protocol", "target", "git", "temperature", "max_tokens", "top_p", "passes", "n_", "command", "prefill", "sampling", "base")):
                        print("   ", pre + k, "=", s[:300])
        show(m)
    except Exception as e:
        print("   no run_meta:", repr(e)[:200])
