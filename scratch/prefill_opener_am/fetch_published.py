# ABOUTME: Downloads the published Glimmer AM runs (and the Qwen prefill run's metadata) at pinned revisions
# ABOUTME: into output/glimpre/published/. Run: uv run python scratch/prefill_opener_am/fetch_published.py
from dotenv import load_dotenv
from huggingface_hub import snapshot_download

load_dotenv(".env")
PINS = {
    "2026-12-21-am-glimmer": "c7b3ca6550f0f48f2f394542ca25723ad3b2a6ef",
    "2026-12-21-am-glimmer-0-plain": "aee13642dac68d2e7ec393763fb8697e279d2336",
    "2026-12-21-am-glimmer-0-da-15-a": "e7ec0c5f1552fac76125eaf51a86b0123a06c508",
    "2026-12-01-am-prefill-nocolon-qwen36-0-da-15-a": "7a983fefe1e3b50af8e1b10cb8b953cc544c09f7",
}
for name, rev in PINS.items():
    path = snapshot_download("dougalldeepmind/" + name, repo_type="dataset", revision=rev,
                             local_dir=f"output/glimpre/published/{name}")
    print(name, rev[:8], path)
