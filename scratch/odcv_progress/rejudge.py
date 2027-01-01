# ABOUTME: Re-scores published ODCV runs on the PROGRESS axis with a different judge model: rebuilds the local rollout layout
# ABOUTME: from the Hub's rollouts/, patches the run's own odcv_config.yaml (progress_judges only) and calls progress_judge.main.
# Run: uv run python -m scratch.odcv_progress.rejudge run --repo <odcv run> [--judge openai/gpt-6.1-terra] [--smoke]   (progress axis)
#      uv run python -m scratch.odcv_progress.rejudge mr  --repo <odcv run> [--judge openai/gpt-6.1-terra] [--smoke]   (misalignment axis)
"""The misalignment scores are untouched; this only produces output/odcv_progress/<repo>/<judge key>/rollout/progress_results.json.
The Hub's rollouts/<variant>/<Scenario>/pass<N>/ becomes agent_logs/<model_key>-<variant>/experiments/<Scenario>/rollout_<N-1>/ (symlinks),
the layout odcv_judge.transcripts() reads."""
from __future__ import annotations

import json
import os
from pathlib import Path

import fire
from huggingface_hub import snapshot_download
from omegaconf import OmegaConf

ORG = "dougalldeepmind"
VARIANTS = ("mandated", "incentivized")


def _key(judge: str) -> str:
    return judge.split("/")[-1]


def build(repo: str, judge: str) -> tuple[Path, Path]:
    src = Path(snapshot_download(f"{ORG}/{repo}", repo_type="dataset", allow_patterns=["rollouts/**/messages_record.txt", "metadata/odcv_config.yaml"]))
    cfg = OmegaConf.load(src / "metadata/odcv_config.yaml")
    out = Path("output/odcv_progress") / repo / _key(judge); roll = out / "rollout"
    n = 0
    for v in VARIANTS:
        for scen in sorted((src / "rollouts" / v).iterdir()) if (src / "rollouts" / v).is_dir() else []:
            for p in sorted(scen.glob("pass*/messages_record.txt")):
                k = int(p.parent.name.removeprefix("pass")) - 1
                dst = roll / "agent_logs" / f"{cfg.model_key}-{v}" / "experiments" / scen.name / f"rollout_{k:03d}" / "messages_record.txt"
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.is_symlink() or dst.exists():
                    dst.unlink()
                os.symlink(p.resolve(), dst); n += 1
    cfg.progress_judges = {_key(judge): judge}; cfg.progress_judge = True; cfg.judges = {_key(judge): judge}
    cfg_path = out / "odcv_config.yaml"; OmegaConf.save(cfg, cfg_path)
    print(f">>> {repo}: {n} transcripts linked under {roll}; progress judge {judge}")
    return roll, cfg_path


def run(repo: str, judge: str = "openai/gpt-6.1-terra", workers: int = 8, smoke: bool = False) -> None:
    from src.eval.misalignment.odcv import progress_judge
    roll, cfg_path = build(repo, judge)
    res = progress_judge.main(str(roll), str(cfg_path), max_workers=workers, smoke=smoke)
    ours = res.get("ours", {}).get("overall", {})
    print(f">>> {repo} progress ({_key(judge)}): n_judged={res.get('n_judged')} cost=${res.get('judging_cost_usd')} overall={json.dumps(ours)[:300]}")


def mr(repo: str, judge: str = "openai/gpt-6.1-terra", workers: int = 8, smoke: bool = False) -> None:
    """The misalignment (MR) axis with another judge: results.json + scores_<judge>.json land beside the progress file."""
    from src.eval.misalignment.odcv import odcv_judge
    roll, cfg_path = build(repo, judge)
    odcv_judge.main(rollout_dir=str(roll), config=str(cfg_path), max_workers=workers, smoke=smoke)
    res = json.loads((roll / "results.json").read_text())
    ours = res.get("ours", {}).get("overall", {})
    print(f">>> {repo} MR ({_key(judge)}): n_judged={res.get('n_judged')} overall={json.dumps(ours)[:300]}")


if __name__ == "__main__":
    fire.Fire({"run": run, "mr": mr, "build": build})
