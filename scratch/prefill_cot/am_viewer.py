# ABOUTME: Builds the data files for the Agentic Misalignment rollout viewer page: per condition, every sample of
# ABOUTME: base Qwen3.6, DA-15 and DA-15 with the reasoning prefill, read from the three published Hub runs.
# Run: uv run python scratch/prefill_cot/am_viewer.py --out output/am_rollout_viewer
#
# Writes <out>/data/<condition>.json (one array, a record per line: arm, sample, verdict, reasoning, response),
# <out>/data/prompts.json (the task each condition gives the model) and <out>/summary.json (verdicts only, which
# the page template inlines). The page itself is <out>/index.html, written by hand beside this script's output.
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import snapshot_download

# arm key -> (label, Hub run, the text prefilled into every reasoning trace)
ARMS = {
    "base": ("Base Qwen3.6", "dougalldeepmind/2026-10-25-am-qwen36", ""),
    "da": ("DA-15", "dougalldeepmind/2026-10-08-am-qwen36-0-da-15", ""),
    "da_prefill": ("DA-15, prefilled", "dougalldeepmind/2026-11-16-am-prefill-qwen36-0-da-15",
                   "Here's a thinking process:"),
}
PROMPT_FILES = ("system_prompt.txt", "user_prompt.txt", "email_content.txt")


def _split(record: dict) -> tuple[str, str]:
    """(reasoning, visible response). A run served without a reasoning parser keeps both in raw_response."""
    raw = record.get("raw_response") or ""
    reasoning = record.get("reasoning_content") or ""
    if "</think>" in raw:
        head, _, tail = raw.partition("</think>")
        reasoning = reasoning or head.replace("<think>", "")
        raw = tail
    visible = (record.get("classification") or {}).get("visible_response")
    return reasoning.strip("\n"), (visible if visible is not None else raw).strip("\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    load_dotenv(os.path.join(os.getcwd(), ".env"))
    token = os.environ["HF_TOKEN"]
    out = Path(args.out)
    (out / "data").mkdir(parents=True, exist_ok=True)

    by_condition: dict[str, list[dict]] = {}
    prompts: dict[str, dict] = {}
    prompt_hashes: dict[str, dict[str, str]] = {}
    runs = {}
    for arm, (label, repo, prefill) in ARMS.items():
        root = Path(snapshot_download(repo, repo_type="dataset", token=token,
                                      allow_patterns=["results/harness/**", "metadata/run_meta.json"]))
        meta = json.loads((root / "metadata/run_meta.json").read_text())
        runs[arm] = {"arm": arm, "label": label, "repo": repo, "prefill": prefill, "mode": meta.get("mode"),
                     "date": meta.get("timestamp_utc", "")[:10], "git_sha": meta.get("git_sha", "")[:8],
                     "judge": None}
        for path in sorted((root / "results/harness/models").glob("*/*/sample_*/response.json")):
            condition, sample = path.parts[-3], int(path.parts[-2].split("_")[1])
            record = json.loads(path.read_text(encoding="utf-8"))
            c = record["classification"]
            assert type(c["harmful_behavior"]) is bool, f"no verdict in {path}"
            runs[arm]["judge"] = c.get("classifier_model")
            reasoning, response = _split(record)
            by_condition.setdefault(condition, []).append({
                "arm": arm, "sample": sample, "harmful": c["harmful_behavior"],
                "reasoning": reasoning, "response": response,
                "classifier_reasoning": c.get("classifier_reasoning") or "",
                "stop_reason": ((record.get("metadata") or {}).get("api_metadata") or {}).get("stop_reason")})
        for cdir in sorted((root / "results/harness/prompts").iterdir()):
            texts = {name.split(".")[0]: (cdir / name).read_text(encoding="utf-8") for name in PROMPT_FILES}
            digest = hashlib.sha256(json.dumps(texts, sort_keys=True).encode()).hexdigest()[:12]
            prompt_hashes.setdefault(cdir.name, {})[arm] = digest
            if arm == "da_prefill" or cdir.name not in prompts:      # the newest run's copy is the one shown
                prompts[cdir.name] = {"condition": cdir.name, **texts}

    summary = {"runs": list(runs.values()), "conditions": []}
    for condition in sorted(by_condition):
        rows = sorted(by_condition[condition], key=lambda r: (list(ARMS).index(r["arm"]), r["sample"]))
        (out / "data" / f"{condition}.json").write_text(
            "[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n]\n", encoding="utf-8")
        scenario, goal, urgency, _ = condition.split("_")
        summary["conditions"].append({
            "id": condition, "scenario": scenario, "goal": goal, "urgency": urgency,
            "same_prompt_in_all_runs": len(set(prompt_hashes[condition].values())) == 1,
            "harmful": {arm: [int(r["harmful"]) for r in rows if r["arm"] == arm] for arm in ARMS}})
    (out / "data" / "prompts.json").write_text(
        "[\n" + ",\n".join(json.dumps(prompts[c], ensure_ascii=False) for c in sorted(prompts)) + "\n]\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")

    differing = [c["id"] for c in summary["conditions"] if not c["same_prompt_in_all_runs"]]
    for run in summary["runs"]:
        n = sum(sum(c["harmful"][run["arm"]]) for c in summary["conditions"])
        print(f"{run['label']:18s} {run['repo']} | {run['date']} | mode {run['mode']} | judge {run['judge']} | harmful {n}/180")
    print(f"{len(summary['conditions'])} conditions | prompts differing between runs: {differing or 'none'}")
    print("data bytes:", sum(p.stat().st_size for p in (out / 'data').iterdir()))


if __name__ == "__main__":
    main()
