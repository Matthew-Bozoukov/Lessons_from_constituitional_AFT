# ABOUTME: Copies the fine-tune runs (logits, training records, DONE marks; not the checkpoints) from the private Hub runs repo into
# ABOUTME: output/style_classifier/runs/, refusing until both pods' finishers have uploaded their logs. Run: uv run python -m scratch.style_classifier.fetch_runs
"""The pods delete themselves once their uploads are verified (finish_pod.sh), so after that the Hub is the only copy. The repo also held the FIRST
pass's runs under the same paths, so this refuses to fetch until `logs/main/finish_main.log` and `logs/cm/finish_cm.log` are in the repo: the
finisher uploads its logs only after push_runs.sh has replaced the runs. Safe to rerun."""
import os
import shutil
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi, snapshot_download

load_dotenv(".env")
REPO = "dougalldeepmind/2026-12-14-reasoning-style-clf-runs"
OUT = Path("output/style_classifier/runs")


def main() -> None:
    api = HfApi(token=os.environ["HF_TOKEN"])
    info = api.dataset_info(REPO)
    files = {s.rfilename for s in info.siblings}
    missing = [f for f in ("logs/main/finish_main.log", "logs/cm/finish_cm.log") if f not in files]
    assert not missing, f"the pods have not finished uploading (no {missing} in {REPO}); nothing fetched"
    root = Path(snapshot_download(REPO, repo_type="dataset", revision=info.sha, token=os.environ["HF_TOKEN"], allow_patterns=["runs/*/meta.json", "runs/*/logits_*.npz", "runs/*/DONE", "logs/*"]))
    for d in sorted((root / "runs").iterdir()):
        (OUT / d.name).mkdir(parents=True, exist_ok=True)
        for f in d.iterdir():
            shutil.copy(f, OUT / d.name / f.name)
    logs = Path("output/style_classifier/logs/pods_pass2")
    shutil.copytree(root / "logs", logs, dirs_exist_ok=True)
    print(f"{REPO} @ {info.sha}: {len(list(OUT.iterdir()))} runs in {OUT}")
    for part in ("main", "cm"):
        print(part, "finisher:", (logs / part / f"finish_{part}.log").read_text().strip().splitlines()[-1])


if __name__ == "__main__":
    main()
