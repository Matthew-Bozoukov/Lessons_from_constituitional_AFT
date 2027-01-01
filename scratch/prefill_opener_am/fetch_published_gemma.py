# ABOUTME: Downloads the published Gemma 4 AM runs (base, DA-15 a, control) at their current head revisions
# ABOUTME: into output/glimpre/published/ and prints the revisions. Run: uv run python scratch/prefill_opener_am/fetch_published_gemma.py
from dotenv import load_dotenv
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.utils import disable_progress_bars

load_dotenv(".env")
disable_progress_bars()
api = HfApi()
for name in ["2026-12-20-am-gemma4", "2026-12-20-am-gemma4-0-da-15-a", "2026-12-20-am-gemma4-0-plain"]:
    rev = api.dataset_info("dougalldeepmind/" + name).sha
    snapshot_download("dougalldeepmind/" + name, repo_type="dataset", revision=rev,
                      local_dir=f"output/glimpre/published/{name}")
    print(name, rev)
