# ABOUTME: Downloads named eval runs from the Hub at their current head into output/glimpre/published/<name>
# ABOUTME: and prints each revision. Run: uv run python scratch/prefill_opener_am/fetch_run.py <run name> [...]
import sys

from dotenv import load_dotenv
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.utils import disable_progress_bars

load_dotenv(".env")
disable_progress_bars()
api = HfApi()
for name in sys.argv[1:]:
    info = api.dataset_info("dougalldeepmind/" + name)
    snapshot_download("dougalldeepmind/" + name, repo_type="dataset", revision=info.sha,
                      local_dir=f"output/glimpre/published/{name}")
    print(name, info.sha, "private" if info.private else "public", info.tags)
