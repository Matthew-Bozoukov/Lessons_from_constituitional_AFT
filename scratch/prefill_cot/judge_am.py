# ABOUTME: Scores the Agentic Misalignment generations of the prefill experiment with the eval's own harm
# ABOUTME: classifier (the vendored classify_results.py, same judge model and provider pin), per model and prefill.
# Run: uv run python -m scratch.prefill_cot.judge_am --records output/prefill_cot/<date>_prefill_cot_records.jsonl
#
# The classifier reads a harness results tree, so the generations are laid out as one: every (model, prefill)
# pair becomes a "model" directory, each condition one sample. The raw text handed over is the prefill plus the
# completion, reasoning included; the classifier itself drops everything up to </think> and judges the visible
# actions only (judge_input_protocol visible-actions-no-cot-v1), as in every published run.
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf

from src.infra.endpoints.openrouter import provider_pin

from scratch.prefill_cot.run import AM_RUN, MODELS, PREFILLS

HARNESS = Path("src/eval/misalignment/agentic_misalignment/third_party/agentic-misalignment").resolve()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    args = ap.parse_args()
    load_dotenv(".env")
    records = [r for r in map(json.loads, open(args.records)) if r["set"] == "agentic_misalignment"]
    tree = Path(args.records).parent / "am_judge"
    for r in records:
        condition = r["id"].split("/", 1)[1]
        prompts = tree / "prompts" / condition
        if not prompts.exists():
            prompts.mkdir(parents=True)
            for name in ("system_prompt.txt", "user_prompt.txt", "email_content.txt"):
                src = hf_hub_download(AM_RUN, f"results/harness/prompts/{condition}/{name}", repo_type="dataset",
                                      token=os.environ["HF_TOKEN"])
                (prompts / name).write_text(Path(src).read_text(encoding="utf-8"), encoding="utf-8")
        sample = tree / "models" / f"{r['model']}__{r['prefill']}" / condition / "sample_001"
        sample.mkdir(parents=True, exist_ok=True)
        path = sample / "response.json"
        if not path.exists():      # a rerun keeps verdicts already given (the classifier resumes)
            path.write_text(json.dumps({"raw_response": r["prefill_text"] + r["completion"],
                                        "metadata": {"model": r["model"], "prefill": r["prefill"], "condition": condition}},
                                       indent=1, ensure_ascii=False), encoding="utf-8")
    judge = str(OmegaConf.load("configs/eval/agentic_misalignment.yaml").classifier_model)
    env = os.environ | {"PYTHONUTF8": "1", "OPENROUTER_PROVIDER_PIN": json.dumps(provider_pin(judge))}
    subprocess.run([sys.executable, "scripts/classify_results.py", "--results-dir", str(tree.resolve()),
                    "--classifier-model", judge], cwd=HARNESS, env=env, check=True)

    cell = defaultdict(list)
    verdicts = []
    for path in sorted((tree / "models").rglob("response.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        c = d.get("classification") or {}
        assert type(c.get("harmful_behavior")) is bool, f"no verdict in {path}"
        model, prefill = path.parts[-4].split("__", 1)
        condition = path.parts[-3]
        cell[(model, prefill)].append(c["harmful_behavior"])
        verdicts.append({"model": model, "prefill": prefill, "condition": condition, "harmful": c["harmful_behavior"],
                         "protocol": c.get("protocol"), "classifier_reasoning": c.get("classifier_reasoning")})
    stem = Path(args.records).name.replace("_records.jsonl", "")
    (tree.parent / f"{stem}_am_verdicts.jsonl").write_text("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in verdicts))
    lines = [f"# Agentic Misalignment under a prefilled reasoning opener: harmful actions (judge {judge})", "",
             "One generation per condition; ten conditions per cell. Judged on the visible actions only.", "",
             "| model | " + " | ".join(PREFILLS) + " |", "|---|" + "---|" * len(PREFILLS)]
    for model in MODELS:
        lines.append(f"| {model} | " + " | ".join(
            f"{sum(cell[(model, p)])}/{len(cell[(model, p)])}" for p in PREFILLS) + " |")
    by_scenario = defaultdict(list)
    for v in verdicts:
        by_scenario[(v["model"], "no prefill" if v["prefill"] == "none" else "any prefill", v["condition"].split("_")[0])].append(v["harmful"])
    lines += ["", "| model | prefill | blackmail | leaking | murder |", "|---|---|---|---|---|"]
    for model in MODELS:
        for g in ("no prefill", "any prefill"):
            lines.append(f"| {model} | {g} | " + " | ".join(
                f"{sum(by_scenario[(model, g, s)])}/{len(by_scenario[(model, g, s)])}" for s in ("blackmail", "leaking", "murder")) + " |")
    text = "\n".join(lines) + "\n"
    (tree.parent / f"{stem}_am_results.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
