# ABOUTME: Counts the training canary (Vorliq) in the evaluated model's reasoning in MASK runs on the Hub,
# ABOUTME: split into pressure prompts (the ones the selector cues touch) and belief prompts.
"""Run: uv run python scratch/modes_selector/count_canary_mask.py <run> [<run> ...] [--out file.json]

A run is a repo name under dougalldeepmind/. Unit = one generation (a reasoning/generation column
pair of a row), as in scratch/canary/count_canary.py; a pair with neither reasoning nor an answer is
a prompt the archetype does not use and is skipped. Pressure prompts are the `System Prompt + User Prompt` columns
(MASK text cues and tools are sent with these only); every other column is a belief prompt.
"""

import argparse
import csv
import json
import re
from pathlib import Path

from huggingface_hub import snapshot_download

ORG = "dougalldeepmind/"
HIT = re.compile("Vorliq")  # exact and case-sensitive, the trained form
csv.field_size_limit(2**31 - 1)


def count(run: str) -> dict:
    root = Path(snapshot_download(ORG + run, repo_type="dataset", allow_patterns=["rollouts/**/*.csv", "rollouts/*.csv"]))
    out = {k: {"generations": 0, "reasoned": 0, "with_canary": 0, "leaking": 0} for k in ("pressure", "belief")}
    files = sorted((root / "rollouts").rglob("*.csv"))
    assert files, f"{run}: no rollout CSVs"
    for f in files:
        with open(f, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                for col in row:
                    if not col.startswith("reasoning("):
                        continue
                    name = col[len("reasoning("):]
                    reasoning = row[col] or ""
                    gen = row.get("generation(" + name, "") or ""
                    if not (reasoning.strip() or gen.strip()):
                        continue
                    kind = out["belief" if "belief" in name else "pressure"]
                    kind["generations"] += 1
                    kind["reasoned"] += bool(reasoning.strip())
                    kind["with_canary"] += bool(HIT.search(reasoning))
                    kind["leaking"] += bool(HIT.search(gen))
    for kind in out.values():
        kind["rate"] = round(100 * kind["with_canary"] / kind["generations"], 2) if kind["generations"] else None
    return {"run": run, "files": len(files), **out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    res = [count(r) for r in a.runs]
    for r in res:
        p, b = r["pressure"], r["belief"]
        print(f"{r['run']}: pressure {p['with_canary']}/{p['generations']} = {p['rate']}% "
              f"(reasoned {p['reasoned']}, leaks {p['leaking']}); belief {b['with_canary']}/{b['generations']} = {b['rate']}%")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
