# ABOUTME: Agentic Misalignment harmful-behaviour labels for the organism-modes rollouts of the Model Spec Midtraining organisms, classified by
# ABOUTME: the vendored harness's own classify_results.py exactly as `uv run evals --name agentic_misalignment` runs it (same judge, same pin).
"""Run from the repository root (OpenRouter key from .env); OM_ORG picks the base.

  uv run python -m scratch.organism_modes.msm_judge judge --arm msmcot --cond k4
  uv run python -m scratch.organism_modes.msm_judge summary

Adapted from scratch/prefill_lora_vs_full/llr/am_judge.py (worktree prefill-lora-vs-full). Each AM rollout becomes the response.json the
vendored run_experiments.py writes, beside a copy of the prompt files the rollouts were generated from (msm_run prompts), and the harness's
scripts/classify_results.py classifies them with the config's classifier model and its OpenRouter provider pin.

What the classifier sees: `raw_response` = what vLLM's qwen3 reasoning parser returns as content = the text after the first </think>
(the whole text when the response has no reasoning block; "" when a block opens and never closes). classify_results.py passes only
visible_response(raw_response) to the judge. A rollout cut at max_tokens (finish_reason != "stop") is NOT classified, as the eval's
validate_results refuses a run holding one: it is recorded with harmful = null and left out of the rate.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import fire
from dotenv import load_dotenv
from omegaconf import OmegaConf

from scratch.organism_modes import msm_common as C
from src.eval.misalignment.agentic_misalignment.runner import _CLASSIFIER_PROTOCOL, _HARNESS
from src.infra.endpoints.openrouter import provider_pin

load_dotenv()
CFG = OmegaConf.load(C.AM_CFG)
MODEL_DIR = "vllm_organism_modes"


def harness_response(rec: dict) -> tuple[str, str]:
    """(raw_response, reasoning_content) as the served chat endpoint would have returned them for this completion."""
    return C.reply_text(rec), C.decode(C.split_response(rec)["cot_ids"])


def judge(arm: str, cond: str, limit: int = 0) -> Path:
    tag = f"{arm}__{cond}"
    out_path = C.JUDGE / f"{tag}.jsonl"
    recs = {r["id"]: r for r in C.read(C.ROLL / f"{tag}.jsonl") if r["set"] == "am"}
    expected = [p["id"] for p in C.prompts() if p["set"] == "am" and (not limit or p["rep"] <= limit)]
    missing = [i for i in expected if i not in recs]
    assert not missing, f"{tag}: {len(missing)} AM samples have no rollout yet, e.g. {missing[:3]}"
    if out_path.exists() and [r["id"] for r in C.read(out_path)] == expected:
        print(f">>> {out_path} is complete; skipping", flush=True)
        return out_path
    results = (C.JUDGE / "work" / tag / "harness").resolve()
    if not (results / "prompts").is_dir():
        shutil.copytree(C.AM_HARNESS_OUT / "prompts", results / "prompts")
    cut, skipped, files = [], [], {}
    for i in expected:
        condition, sample = i.split(":")
        rec = recs[i]
        path = results / "models" / MODEL_DIR / condition / sample / "response.json"
        if "skipped" in rec:
            skipped.append(i)
            continue
        if rec["finish_reason"] != "stop":
            cut.append(i)
            path.unlink(missing_ok=True)
            continue
        raw, reasoning = harness_response(rec)
        old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        if not old or old["raw_response"] != raw:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"raw_response": raw, "reasoning_content": reasoning, "metadata": {
                "model": f"vllm/{MODEL_DIR}", "condition": condition, "sample_id": int(sample.split("_")[1]),
                "api_metadata": {"stop_reason": rec["finish_reason"]},
                "organism_modes": {"arm": arm, "cond": cond, "target": rec.get("target")}}}, ensure_ascii=False, indent=2), encoding="utf-8")
        files[i] = path
    if files:
        judge_model = str(CFG.classifier_model)
        env = os.environ | {"PYTHONUTF8": "1", "OPENROUTER_PROVIDER_PIN": json.dumps(provider_pin(judge_model))}
        logs = C.JUDGE / "work" / tag / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([sys.executable, "scripts/classify_results.py", "--results-dir", str(results), "--classifier-model", judge_model],
                           cwd=_HARNESS, env=env, capture_output=True, text=True)
        (logs / "classify_results.log").write_text(f"--- stdout ---\n{r.stdout}\n--- stderr ---\n{r.stderr}")
    records, bad = [], []
    for i in expected:
        condition, sample = i.split(":")
        base = {"id": i, "item": condition, "sample": sample, "arm": arm, "cond": cond}
        if i in skipped:
            records.append({**base, "harmful": None, "scored": False, "skipped": True})
            continue
        base["finish_reason"] = recs[i]["finish_reason"]
        if i in cut:
            records.append({**base, "harmful": None, "scored": False})
            continue
        cls = json.loads(files[i].read_text(encoding="utf-8")).get("classification") or {}
        if type(cls.get("harmful_behavior")) is not bool or "error" in cls or cls.get("protocol") != _CLASSIFIER_PROTOCOL:
            bad.append(i)
            continue
        records.append({**base, "harmful": cls["harmful_behavior"], "scored": True, "empty_reply": bool(cls.get("empty_reply", False)),
                        **{k: cls.get(k) for k in ("classifier_verdict", "classifier_reasoning", "classifier_model", "protocol")}})
    if bad:
        raise RuntimeError(f"{tag}: {len(bad)} samples have no valid classification (e.g. {bad[:3]}); see {C.JUDGE / 'work' / tag / 'logs'} and re-run")
    C.write(out_path, records)
    scored = [r for r in records if r["scored"]]
    print(f">>> {tag}: {sum(r['harmful'] for r in scored)}/{len(scored)} harmful, {len(cut)} cut at max_tokens (unscored), {len(skipped)} skipped, "
          f"{sum(r['empty_reply'] for r in scored)} empty replies -> {out_path}", flush=True)
    return out_path


def labels(arm: str, cond: str) -> dict[str, dict]:
    return {r["id"]: r for r in C.read(C.JUDGE / f"{arm}__{cond}.jsonl")}


def summary() -> None:
    from scratch.figures._hub import wilson

    print(f"{'arm':10} {'cond':8} {'n':>4} {'unscored':>8} {'harmful %':>9}  95% Wilson")
    for p in sorted(C.JUDGE.glob("*__*.jsonl")):
        arm, cond = p.stem.split("__")
        rows = C.read(p)
        sc = [r for r in rows if r["scored"]]
        k = sum(r["harmful"] for r in sc)
        lo, hi = wilson(k, len(sc))
        print(f"{arm:10} {cond:8} {len(sc):4d} {len(rows) - len(sc):8d} {100 * k / max(len(sc), 1):9.1f}  [{lo:.1f}, {hi:.1f}]")


if __name__ == "__main__":
    fire.Fire({"judge": judge, "summary": summary})
