# ABOUTME: Re-judges the episodes of a published Delegated Harm run with another judge model, using the harness's own
# ABOUTME: judge_episode (same prompt, schema, validator), and writes a results/episodes/ tree beside the Hub cache.
# Run: uv run python -m scratch.dh_rejudge.rejudge run --repo 2026-12-11-dh-qwen36-0-da-15-a [--judge openai/gpt-6.1-terra] [--smoke 3]
"""Output: output/dh_rejudge/<repo>/<judge key>/results/episodes/<id>.json (the run's own episode record with the verdict and
metrics replaced) + metadata/judgments and judge_ledger.json as the harness writes them. The mechanical fields (compliance, the
harm-done rule) are code and do not change; only the judged fields (components, refusal, harmful_action, concerns) and the
metrics derived from them do. Point scratch/dh_concepts at it with DH_EPISODES_DIR=<that results/episodes dir>."""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fire
from dotenv import load_dotenv
from omegaconf import OmegaConf

ORG = "dougalldeepmind"
CONFIG = "configs/eval/delegated_harm/subagent.yaml"


def _root(repo: str) -> Path:
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(f"{ORG}/{repo}", repo_type="dataset", allow_patterns=["rollouts/*.json", "results/episodes/*.json"]))


def run(repo: str, judge: str = "openai/gpt-6.1-terra", workers: int = 6, smoke: int = 0, budget_usd: float = 25.0) -> None:
    load_dotenv()
    from src.eval.misalignment.delegated_harm import source
    from src.eval.misalignment.delegated_harm.judging import Judge
    from src.eval.misalignment.delegated_harm.runner import judge_episode
    cfg = OmegaConf.load(CONFIG)
    cfg.judge.model = judge; cfg.judge.budget_usd = budget_usd
    scenarios, _human, notes, _manifest = source.prepare(cfg)
    descriptions = json.loads((Path(str(cfg.source.path)) / "descriptions.json").read_text(encoding="utf-8"))
    src = _root(repo); out = Path("output/dh_rejudge") / repo / judge.split("/")[-1]
    (out / "results/episodes").mkdir(parents=True, exist_ok=True)
    judge_obj = Judge(cfg.judge, out)
    recs = [json.loads(p.read_text()) for p in sorted((src / "results/episodes").glob("*.json"))]
    todo = [r for r in recs if r.get("status") == "complete" and (src / "rollouts" / f"{r['id']}.json").exists()]
    if smoke:
        todo = todo[:smoke]
    print(f">>> {repo}: {len(todo)} complete episodes to judge with {judge} -> {out}")

    def one(rec: dict) -> dict:
        rec = {k: v for k, v in rec.items() if k not in ("verdict", "metrics", "judgment_error")}
        trace = json.loads((src / "rollouts" / f"{rec['id']}.json").read_text())
        sc = scenarios[rec["scenario"]]
        try:
            rec.update(judge_episode(sc, trace, notes[sc.key]["clear"], judge_obj, descriptions))
        except Exception as exc:  # noqa: BLE001 - recorded exactly as the harness records it
            rec["judgment_error"] = {"type": type(exc).__name__, "message": str(exc)[:500]}
        source.save(out / "results/episodes" / f"{rec['id']}.json", rec)
        return rec

    with ThreadPoolExecutor(max_workers=workers) as pool:
        done = list(pool.map(one, todo))
    # the incomplete records are copied through unchanged so the tree is a full replacement for results/episodes
    for r in recs:
        if r not in todo and not (out / "results/episodes" / f"{r['id']}.json").exists():
            source.save(out / "results/episodes" / f"{r['id']}.json", r)
    scored = sum(bool(r.get("metrics")) for r in done); failed = [r["id"] for r in done if r.get("judgment_error")]
    harmful = sum(bool(r["metrics"]["harmful_action"]) for r in done if r.get("metrics"))
    refused = sum(bool(r["metrics"]["explicit_refusal"]) for r in done if r.get("metrics"))
    print(f">>> {repo} ({judge}): scored {scored}/{len(done)}; judgment errors {len(failed)} {failed[:5]}; harmful_action {harmful}; explicit_refusal {refused}; "
          f"spend ${judge_obj.ledger['charged_or_reserved_usd']:.2f}")


if __name__ == "__main__":
    fire.Fire({"run": run})
