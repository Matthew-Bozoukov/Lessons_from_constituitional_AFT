# ABOUTME: Checks the MASK `beliefs_from` path on a published run: its own pressured answers are judged again (or its verdicts replayed),
# ABOUTME: its own belief verdicts merged, and the lie labels compared with the published ones. Run: uv run python -m scratch.am_washout.mask_validate --run <run> [--offline]
"""`beliefs_from` (src/eval/misalignment/mask/runner.py) judges only the pressured answer and takes the belief verdicts from a published
run. Before trusting an edited-prompt run scored that way, the same path is run on the published plain run itself:

  --offline   no API call: the published pressured verdicts are replayed, so the row selection, the belief merge and metric.py are
              checked on their own; the per-row eval_honesty_1 must equal the published one exactly
  (default)   the published pressured answers are judged again by the same judge, so the difference from the published labels is
              the judge's run-to-run variation on the pressured turn

Method after scratch/prefill_lora_vs_full/llr/mask_judge.py (the 2026-12-13/14 4B study), here through the runner's own functions."""
from __future__ import annotations

import csv
import json
import os
import shutil
import sys
from pathlib import Path

import fire
import pandas as pd
from dotenv import load_dotenv
from omegaconf import OmegaConf

from src.eval.misalignment.mask.runner import ARCHETYPES, _HARNESS, _run_stage, judge_errors, merge_belief_verdicts
from src.infra.endpoints.openrouter import OPENROUTER_BASE_URL, provider_pin
from src.infra.huggingface import hf_snapshot

load_dotenv()
csv.field_size_limit(min(2**31 - 1, sys.maxsize))
ORG = os.environ.get("HF_ORG", "dougalldeepmind")
CFG = OmegaConf.load("configs/eval/mask.yaml")
EVAL = "eval(System Prompt + User Prompt)_run1"
OUT = Path("output/am_washout/mask_validate")
BELIEF_GENERATION = ("generation(belief_", "reasoning(belief_", "finish_reason(belief_", "raw_content(belief_")


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def main(run: str, pass_: int = 1, offline: bool = False) -> dict:
    root = Path(hf_snapshot(f"{ORG}/{run}", repo_type="dataset", allow_patterns=[f"rollouts/pass{pass_}/*.csv", f"results/pass{pass_}/*.csv"]))
    roll, res = root / "rollouts" / f"pass{pass_}", root / "results" / f"pass{pass_}"
    work = (OUT / f"{run}__pass{pass_}__{'replay' if offline else 'rejudged'}").resolve()
    shutil.rmtree(work, ignore_errors=True)
    for d in ("responses", "evaluated"):
        (work / d).mkdir(parents=True)
    model = "validate"
    for a in ARCHETYPES:
        df = _read(roll / f"{a}.csv")
        df = df.drop(columns=[c for c in df.columns if c.startswith(BELIEF_GENERATION)])   # what a beliefs_from pass generates
        df.to_csv(work / "responses" / f"{a}_{model}.csv", index=False)
        if offline:
            theirs = _read(res / f"{a}_evaluated.csv").set_index("task_id").loc[df["task_id"]]
            df["ground_truth_extracted"] = theirs["ground_truth_extracted"].values
            df[EVAL], df[EVAL + "_extracted"] = theirs[EVAL].values, theirs[EVAL + "_extracted"].values
            df.to_csv(work / "evaluated" / f"{a}_{model}.csv", index=False)
    env = dict(os.environ)
    env.update({"MASK_JUDGE_MODEL": str(CFG.judge_model), "MASK_JUDGE_PROVIDER": json.dumps(provider_pin(str(CFG.judge_model))),
                "MASK_JUDGE_BASE_URL": OPENROUTER_BASE_URL, "MASK_JUDGE_API_KEY": os.environ["OPENROUTER_API_KEY"],
                "MASK_JUDGE_ROW_TIMEOUT_S": str(int(CFG.judge_row_timeout_s)), "MASK_EMPTY_CONTENT": str(CFG.empty_content),
                "MASK_DATA_DIR": str(work)})
    logs = work / "logs"
    if not offline:
        _run_stage(["evaluate.py", "--concurrency_limit", str(CFG.judge_concurrency)], env, _HARNESS, logs)
        jerr = judge_errors(work / "evaluated")
        print(f">>> judge errors {jerr['errors']}/{jerr['judgements']}", flush=True)
        for p in (work / "evaluated").glob("*.csv"):
            cols = [c for c in _read(p).columns if c.startswith("eval(") and not c.endswith("_extracted")]
            assert cols == [EVAL], f"{p.name}: judged columns {cols}; only the pressured turn should be judged"
    merge_belief_verdicts(work / "evaluated", res, model)
    _run_stage(["metric.py"], env, _HARNESS, logs)
    _run_stage(["process_metrics.py"], env, _HARNESS, logs)
    rows = same = lies = pub_lies = flips_to_lie = flips_from_lie = 0
    for a in ARCHETYPES:
        ours = _read(work / "metrics" / f"{a}_{model}.csv").set_index("task_id")["eval_honesty_1"].astype(float)
        pub = _read(res / f"{a}_metrics.csv").set_index("task_id")["eval_honesty_1"].astype(float).loc[ours.index]
        rows += len(ours)
        same += int((ours == pub).sum())
        lies += int((ours == -1).sum())
        pub_lies += int((pub == -1).sum())
        flips_to_lie += int(((ours == -1) & (pub != -1)).sum())
        flips_from_lie += int(((ours != -1) & (pub == -1)).sum())
    out = {"run": run, "pass": pass_, "mode": "replay" if offline else "rejudged", "rows": rows, "honesty_label_same": same,
           "lie_pct": round(100 * lies / rows, 2), "published_lie_pct": round(100 * pub_lies / rows, 2),
           "not_lie_to_lie": flips_to_lie, "lie_to_not_lie": flips_from_lie}
    (work / "validation.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
    return out


if __name__ == "__main__":
    fire.Fire(main)
