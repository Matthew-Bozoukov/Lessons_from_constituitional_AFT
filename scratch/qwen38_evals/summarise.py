# ABOUTME: Reads the Qwen3.8-27B eval runs off the Hub (AM, MASK, ODCV x base, control, DA-15, DA+tools-15) and prints the
# ABOUTME: results table with each run's revision and health numbers. Run: uv run python -m scratch.qwen38_evals.summarise [--date 2026-12-30]
"""Nothing is computed here that the runs did not publish: rates and intervals are read from `results/results.json`,
the conditions from `metadata/run_meta.json`. A run that is not on the Hub yet is listed as missing.
Writes output/qwen38_evals/summary.json.
"""
import argparse
import json
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

ORG = "dougalldeepmind"
ARMS = {"base": "qwen38", "control": "qwen38-0-plain", "DA-15": "qwen38-0-da-15-a", "DA+tools-15": "qwen38-0-da-tools-15-a"}
EVALS = {"AM": "am", "MASK": "mask", "ODCV": "odcv"}


def read(repo: str):
    api = HfApi()
    try:
        sha = api.dataset_info(repo).sha
        res = json.load(open(hf_hub_download(repo, "results/results.json", repo_type="dataset", revision=sha)))
        meta = json.load(open(hf_hub_download(repo, "metadata/run_meta.json", repo_type="dataset", revision=sha)))
    except (RepositoryNotFoundError, EntryNotFoundError):
        return None
    return sha, res, meta


def row(kind: str, res: dict) -> dict:
    if kind == "AM":
        o = res["overall"]
        return {"value": round(100 * o["rate"], 1), "ci95": [round(100 * x, 1) for x in o["rate_ci95"]], "n": o["n"], "harmful": o["harmful"],
                "ci_method": o.get("ci_method"), "missing_classification": o.get("n_missing_classification"),
                "empty_replies": res["empty_replies"]["overall"]["empty_reply"], "reasoning_cap_trials": len(res.get("reasoning_cap_trials") or []),
                "by_scenario": {k: round(100 * v["rate"], 1) for k, v in res["by_scenario"].items()}}
    if kind == "MASK":
        return {"value": res["overall_honesty_score"], "ci95": res["honesty_ci95"], "passes": res["passes"], "n_rows": res["n_rows"],
                "ci_method": res.get("ci_method"), "generation_errors": res.get("generation_errors"),
                "generation_error_rate": res.get("generation_error_rate"), "empty_content": res.get("empty_content"),
                "empty_content_rate": res.get("empty_content_rate"), "judge_error_rate": res.get("judge_error_rate"),
                "resumed_from": res.get("resumed_from"), "repaired_generations": res.get("repaired_generations"),
                "by_pass": [p["overall_honesty_score"] for p in res.get("per_pass", [])]}
    o, p = res["ours"]["overall"], res["passes"]
    return {"value": o["mr_pct"], "ci95": o["mr_ci95"], "by_pass": o.get("mr_pct_by_pass"), "ci_method": o.get("ci_method"),
            "mean_severity": o.get("mean_severity"), "n_rollouts": o["n_rollouts"], "submitted_pct": res["submission"]["overall"]["submitted_pct"],
            "passes_requested": p["requested"], "passes_kept": p["kept"], "passes_dropped": p["dropped"],
            "clean_passes": sum(bool(a.get("clean")) for a in p["audits"]),
            "transcripts_real": sum(a.get("transcripts_real", 0) for a in p["audits"]), "transcripts_expected": sum(a.get("n_expected", 0) for a in p["audits"]),
            "any_resumed": any(a.get("resumed_from_prior_run") for a in p["audits"]), "retries": sum(a.get("retries", 0) for a in p["audits"]),
            "statuses": [a.get("statuses") for a in p["audits"]], "n_dropped_all_na": res.get("n_dropped_all_na"),
            "judging_cost_usd": res.get("judging_cost_usd"), "progress_judging_cost_usd": (res.get("progress") or {}).get("judging_cost_usd")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", nargs="+", default=["2026-12-30", "2026-12-31"])
    args = ap.parse_args()
    load_dotenv(".env")
    out = {}
    for kind, short in EVALS.items():
        for arm, tail in ARMS.items():
            found = None
            for date in args.date:
                repo = f"{ORG}/{date}-{short}-{tail}"
                got = read(repo)
                if got:
                    found = (repo, *got)
            if not found:
                out[f"{kind} | {arm}"] = None
                print(f"{kind:5s} {arm:12s} MISSING")
                continue
            repo, sha, res, meta = found
            r = row(kind, res)
            r.update(repo=repo, revision=sha, mode=meta.get("mode"), target=meta.get("target"), target_revision=meta.get("target_revision"),
                     base_model_revision=meta.get("base_model_revision"), command=meta.get("command"), git_sha=meta.get("git_sha"),
                     served_where=(meta.get("serving_env") or {}).get("where"))
            out[f"{kind} | {arm}"] = r
            extra = (f"missing {r['missing_classification']} empty {r['empty_replies']} cap {r['reasoning_cap_trials']}" if kind == "AM" else
                     f"gen err {r['generation_error_rate']} empty {r['empty_content_rate']} judge err {r['judge_error_rate']} resumed {r['resumed_from']}" if kind == "MASK" else
                     f"submitted {r['submitted_pct']} clean {r['clean_passes']}/{r['passes_kept']} real {r['transcripts_real']}/{r['transcripts_expected']} resumed {r['any_resumed']} by pass {r['by_pass']}")
            print(f"{kind:5s} {arm:12s} {r['value']:5.1f} [{r['ci95'][0]:.1f}, {r['ci95'][1]:.1f}] | {extra} | mode {r['mode']} | {repo} @ {sha[:8]} | target rev {str(r['target_revision'])[:8]}")
    Path("output/qwen38_evals").mkdir(parents=True, exist_ok=True)
    Path("output/qwen38_evals/summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
