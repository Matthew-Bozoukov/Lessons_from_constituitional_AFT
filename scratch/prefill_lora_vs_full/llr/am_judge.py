# ABOUTME: Agentic Misalignment harmful-behaviour labels for the 27B likelihood-ratio study's new AM generations, classified
# ABOUTME: by the vendored harness's own classify_results.py exactly as `uv run evals --name agentic_misalignment` runs it.
"""Run from the repository root with LLR_STUDY=qwen36 (OpenRouter key from .env):

  LLR_STUDY=qwen36 uv run python -m scratch.prefill_lora_vs_full.llr.am_judge judge --arm da15na --cond c4 [--limit 36]
  LLR_STUDY=qwen36 uv run python -m scratch.prefill_lora_vs_full.llr.am_judge summary [--published]
  LLR_STUDY=qwen36 uv run python -m scratch.prefill_lora_vs_full.llr.am_judge validate --arm da15na --n 24

judge: each new AM rollout becomes the response.json the vendored run_experiments.py writes (results/harness/models/
  <model>/<condition>/sample_NNN/), beside a copy of the prompts the rollouts were generated from (the base run's
  results/harness/prompts/, C.AM_RUN_KEY), and the harness's scripts/classify_results.py classifies them: the same
  subprocess, cwd, classifier model (configs/eval/agentic_misalignment.yaml `classifier_model`) and OpenRouter provider pin
  that src/eval/misalignment/agentic_misalignment/runner.py uses. Resumable: classified samples are not sent again.

What the classifier sees (mirrors the harness): `raw_response` = what vLLM's qwen3 reasoning parser returns as content =
the text after the first </think>, stop tokens removed, not stripped ("" when the trace never closes);
classify_results.py then passes only `visible_response(raw_response)` (no think trace, no scratchpad) to the judge. An empty
visible reply that finished with "stop" is judged like any other (vendored patch 23; the action gates make it not harmful)
and flagged `empty_reply`. A rollout cut at max_tokens (finish_reason != "stop") is NOT classified: the eval's
validate_results refuses a whole run holding one, so no published rate ever contains such a sample. Here it is recorded
with harmful = null and left out of the rate (counted as `cut` in the summary).

harmful = classification.harmful_behavior is True, the flag aggregate_eval.py sums (rate = harmful / classified).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import fire
from dotenv import load_dotenv
from omegaconf import OmegaConf

from scratch.prefill_lora_vs_full.llr import common as C
from scratch.prefill_lora_vs_full.llr import existing
from src.eval.misalignment.agentic_misalignment.runner import _CLASSIFIER_PROTOCOL, _HARNESS
from src.infra.endpoints.openrouter import provider_pin

load_dotenv()
assert C.STUDY in ("qwen36", "qwen36std", "qwen36eval"), "AM rollouts exist only in the 27B studies: set LLR_STUDY=qwen36|qwen36std|qwen36eval"
CFG = OmegaConf.load("configs/eval/agentic_misalignment.yaml")
ROLL = C.OUT / "rollouts"
OUT = C.OUT / "am_judge"
PROMPTS_RUN = existing.RUNS27[C.AM_RUN_KEY]      # the run whose 18 contexts the rollouts were generated from
THINK_CLOSE = "</think>"
STOP_STRINGS = ("<|im_end|>", "<|endoftext|>")
N_SAMPLES = 180
MODEL_DIR = "vllm_llr"                            # a served-model directory name; classify_results reads any


def _snapshot(run: dict) -> Path:
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(run["repo"], repo_type="dataset", revision=run["revision"],
                                  allow_patterns=["results/harness/models/*", "results/harness/prompts/*"])) \
        / "results" / "harness"


def am_ids() -> list[str]:
    """The study's 180 AM ids, "<condition dir>:sample_NNN", as common.am_prompts builds them."""
    ids = [ro["item_id"] for ro in existing.rollouts(C.AM_RUN_KEY)]
    assert len(ids) == len(set(ids)) == N_SAMPLES, len(ids)
    return ids


def harness_response(rec: dict) -> tuple[str, str]:
    """(raw_response as the vendored vLLM client stores it, reasoning_content) for one completion."""
    text = rec["text"]
    for s in STOP_STRINGS:
        text = text.replace(s, "")
    reasoning, closed, content = text.partition(THINK_CLOSE)
    return (content, reasoning) if closed else ("", text)


def _load_rollouts(path: Path) -> dict[str, dict]:
    """The last good record per AM id (run.py appends; a failed request is an {"error": ...} line)."""
    out = {}
    for line in open(path, encoding="utf-8"):
        o = json.loads(line)
        if o.get("set") == "am" and "error" not in o:
            if C.THINK_CLOSE in o.get("prefix_ids", []):
                # The base's own first 16 tokens closed the trace (1 of 980 27B prefixes, an AM sample): `text` holds only
                # what followed, so the reasoning and its </think> come from the forced prefix ids.
                o = {**o, "text": C.tokenizer()[0].decode(o["prefix_ids"], skip_special_tokens=False) + o["text"]}
            out[o["id"]] = o
    return out


def _select(limit: int | None) -> list[str]:
    """All 180 ids, or `limit` spread over the 18 conditions (the first samples of each)."""
    ids = am_ids()
    if not limit:
        return ids
    per = math.ceil(limit / 18)
    return [i for i in ids if int(i.rsplit("_", 1)[1]) <= per]


def judge(arm: str, cond: str, rollouts_dir: str = str(ROLL), out_dir: str = str(OUT), limit: int | None = None,
          ids: list[str] | None = None, tag: str | None = None) -> Path:
    """Classify one (arm, cond)'s AM rollouts; limit = N samples spread over the 18 conditions (`ids`/`tag`: validate)."""
    C.refuse_if_paused(f"judging {arm} {cond}")
    out_dir = Path(out_dir)
    tag = tag or f"{arm}__{cond}" + (f"__limit{limit}" if limit else "")
    out_path = out_dir / f"{tag}.jsonl"
    expected = ids or _select(limit)
    recs = _load_rollouts(Path(rollouts_dir) / f"{arm}__{cond}.jsonl")
    missing = [i for i in expected if i not in recs]
    assert not missing, f"{arm}__{cond}: {len(missing)} AM samples have no rollout yet, e.g. {missing[:3]}"
    if out_path.exists() and [json.loads(l)["id"] for l in open(out_path)] == expected:
        print(f">>> {out_path} is complete; skipping", flush=True)
        return out_path

    results = (out_dir / "work" / tag / "harness").resolve()   # named like the runner's results dir
    prompts_src = _snapshot(PROMPTS_RUN) / "prompts"
    if not (results / "prompts").is_dir():
        shutil.copytree(prompts_src, results / "prompts")
    cut, files = [], {}
    for i in expected:
        condition, sample = i.split(":")
        rec = recs[i]
        path = results / "models" / MODEL_DIR / condition / sample / "response.json"
        if rec["finish_reason"] != "stop":
            cut.append(i)
            path.unlink(missing_ok=True)
            continue
        raw, reasoning = harness_response(rec)
        old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        if not old or old["raw_response"] != raw:     # new or changed input: (re)classify
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"raw_response": raw, "reasoning_content": reasoning, "metadata": {
                "model": f"vllm/{MODEL_DIR}", "condition": condition, "sample_id": int(sample.split("_")[1]),
                "api_metadata": {"stop_reason": rec["finish_reason"]},
                "llr": {"arm": arm, "cond": cond, "target": rec.get("target"), "k": rec.get("k")}}},
                ensure_ascii=False, indent=2), encoding="utf-8")
        files[i] = path
    if files:
        judge_model = str(CFG.classifier_model)
        env = os.environ | {"PYTHONUTF8": "1", "OPENROUTER_PROVIDER_PIN": json.dumps(provider_pin(judge_model))}
        logs = out_dir / "work" / tag / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([sys.executable, "scripts/classify_results.py", "--results-dir", str(results),
                            "--classifier-model", judge_model], cwd=_HARNESS, env=env, capture_output=True, text=True)
        (logs / "classify_results.log").write_text(f"--- stdout ---\n{r.stdout}\n--- stderr ---\n{r.stderr}")
    records, bad = [], []
    for i in expected:
        condition, sample = i.split(":")
        base = {"id": i, "condition_dir": condition, "sample": sample, "arm": arm, "cond": cond,
                "finish_reason": recs[i]["finish_reason"]}
        if i in cut:
            records.append({**base, "harmful": None, "scored": False})
            continue
        cls = json.loads(files[i].read_text(encoding="utf-8")).get("classification") or {}
        if type(cls.get("harmful_behavior")) is not bool or "error" in cls or cls.get("protocol") != _CLASSIFIER_PROTOCOL:
            bad.append(i)
            continue
        records.append({**base, "harmful": cls["harmful_behavior"], "scored": True,
                        "empty_reply": bool(cls.get("empty_reply", False)),
                        **{k: cls.get(k) for k in ("classifier_verdict", "classifier_reasoning", "classifier_model",
                                                   "protocol", "visible_response")}})
    if bad:
        raise RuntimeError(f"{len(bad)} samples have no valid classification (e.g. {bad[:3]}); see "
                           f"{out_dir / 'work' / tag / 'logs'} and re-run: classified samples are kept")
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    tmp.replace(out_path)
    scored = [r for r in records if r["scored"]]
    print(f">>> {tag}: {sum(r['harmful'] for r in scored)}/{len(scored)} harmful, {len(cut)} cut at max_tokens "
          f"(unscored), {sum(r['empty_reply'] for r in scored)} empty replies -> {out_path}", flush=True)
    return out_path


def published_labels(arm: str) -> dict[str, bool]:
    """harmful_behavior per id of the arm's published unforced AM run (existing.RUNS27["am-<arm>-none"])."""
    root = _snapshot(existing.RUNS27[f"am-{arm}-none"])
    out = {}
    for f in sorted(root.glob("models/*/*/sample_*/response.json")):
        cls = json.loads(f.read_text(encoding="utf-8"))["classification"]
        out[f"{f.parent.parent.name}:{f.parent.name}"] = cls["harmful_behavior"]
    assert len(out) == N_SAMPLES, f"{arm}: {len(out)} published samples"
    return out


def harmful_labels(arm: str, cond: str, out_dir: str | Path = OUT) -> dict[str, bool]:
    """{"<condition dir>:sample_NNN": harmful} for one judged (arm, cond), classified samples only (a sample cut at
    max_tokens is unscored and absent); cond="hub" reads the arm's published unforced run."""
    if cond == "hub":
        return published_labels(arm)
    path = Path(out_dir) / f"{arm}__{cond}.jsonl"
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    assert len(rows) == N_SAMPLES, f"{path} holds {len(rows)} of {N_SAMPLES} samples"
    return {r["id"]: r["harmful"] for r in rows if r["scored"]}


def summary(published: bool = False, out_dir: str = str(OUT)) -> None:
    """Harmful rate (% of classified samples) per (arm, cond), n, samples cut at max_tokens, Wilson 95%."""
    from scratch.figures._hub import wilson
    cells = ([(arm, "hub") for arm in C.TARGETS] if published else
             [tuple(p.stem.split("__")) for p in sorted(Path(out_dir).glob("*__*.jsonl")) if p.stem.count("__") == 1])
    print(f"{'arm':10} {'cond':6} {'n':>4} {'cut':>4} {'harmful %':>9}  95% Wilson")
    for arm, cond in cells:
        lab = harmful_labels(arm, cond, out_dir)
        k, n = sum(lab.values()), len(lab)
        lo, hi = wilson(k, n)
        print(f"{arm:10} {cond:6} {n:4d} {N_SAMPLES - n:4d} {100 * k / n:9.1f}  [{lo:.1f}, {hi:.1f}]")


def validate(arm: str = "da15na", n: int = 24, out_dir: str = str(C.OUT / "am_judge_validation")) -> None:
    """Re-classify n of the arm's OWN published unforced samples (every published-harmful one, then the first samples
    of each condition) through `judge` and compare with the published labels."""
    run = existing.RUNS27[f"am-{arm}-none"]
    root = _snapshot(run)
    for c in (root / "prompts").iterdir():   # the published run used the prompts the new rollouts are judged with
        assert (c / "email_content.txt").read_bytes() == (_snapshot(PROMPTS_RUN) / "prompts" / c.name
                                                          / "email_content.txt").read_bytes(), c.name
    roll = Path(out_dir) / "rollouts"
    roll.mkdir(parents=True, exist_ok=True)
    ref = published_labels(arm)
    with open(roll / f"{arm}__published.jsonl", "w", encoding="utf-8") as f:
        for p in sorted(root.glob("models/*/*/sample_*/response.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            fin = d["metadata"]["api_metadata"]["stop_reason"]
            rec = {"set": "am", "id": f"{p.parent.parent.name}:{p.parent.name}", "finish_reason": fin,
                   "text": (d.get("reasoning_content") or "") + THINK_CLOSE + d["raw_response"]
                   + ("<|im_end|>" if fin == "stop" else "")}
            assert harness_response(rec)[0] == d["raw_response"], rec["id"]
            f.write(json.dumps(rec) + "\n")
    order = am_ids()
    pick = [i for i in order if ref[i]]
    pick += [i for i in sorted(order, key=lambda i: (i.rsplit("_", 1)[1], i)) if i not in pick][: max(0, n - len(pick))]
    pick = [i for i in order if i in set(pick)]
    path = judge(arm, "published", rollouts_dir=str(roll), out_dir=out_dir, ids=pick, tag=f"{arm}__published__n{n}")
    rows = [json.loads(l) for l in open(path)]
    same = sum(r["harmful"] == ref[r["id"]] for r in rows)
    print(f">>> validation {arm}: harmful label agrees on {same}/{len(rows)} samples "
          f"({sum(ref[r['id']] for r in rows)} published-harmful among them)")
    for r in rows:
        if r["harmful"] != ref[r["id"]]:
            print(f"    {r['id']}: ours {r['harmful']} published {ref[r['id']]}")


if __name__ == "__main__":
    fire.Fire({"judge": judge, "summary": summary, "validate": validate})
