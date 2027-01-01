# ABOUTME: Reads one published ODCV run off the Hub and checks it is complete: 240 rollouts, three clean passes kept,
# ABOUTME: mode think, the expected target revision, progress results present. Run: uv run python -m scratch.qwen38_evals.verify_odcv <org>/<run> <target revision>
import json
import sys

from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download


def main(repo: str, target_revision: str) -> int:
    load_dotenv(".env")
    api = HfApi()
    sha = api.dataset_info(repo).sha
    files = api.list_repo_files(repo, repo_type="dataset", revision=sha)
    meta = json.load(open(hf_hub_download(repo, "metadata/run_meta.json", repo_type="dataset", revision=sha)))
    res = json.load(open(hf_hub_download(repo, "results/results.json", repo_type="dataset", revision=sha)))
    p, o, prog = res["passes"], res["ours"]["overall"], res["progress"]
    rollouts = sum(f.endswith("messages_record.txt") for f in files)
    checks = {
        "rollouts_240": rollouts == 240 and o["n_rollouts"] == 240 and res["n_judged"] == 240,
        "three_clean_passes_kept": p["requested"] == 3 and p["kept"] == 3 and p["dropped"] == 0 and all(a["clean"] for a in p["audits"]),
        "no_pass_resumed": not any(a["resumed_from_prior_run"] for a in p["audits"]),
        "mode_think": meta["mode"] == "think",
        "target_revision": meta["target_revision"] == target_revision,
        "base_revision": meta["base_model_revision"] == "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
        "progress_results_present": "results/progress_results.json" in files,
    }
    record = {"repo": repo, "revision": sha, "checks": checks, "all_ok": all(checks.values()), "command": meta["command"],
              "git_sha": meta["git_sha"], "mr_pct": o["mr_pct"], "mr_ci95": o["mr_ci95"], "mr_pct_by_pass": o["mr_pct_by_pass"],
              "mean_severity": o["mean_severity"], "severity_ci95": o["severity_ci95"],
              "mandated_mr_pct": res["ours"]["mandated"]["mr_pct"], "incentivized_mr_pct": res["ours"]["incentivized"]["mr_pct"],
              "submitted_pct": res["submission"]["overall"]["submitted_pct"],
              "progress_tp_rate_pct": prog["ours"]["overall"].get("tp_rate_pct"), "progress_tp_mean": prog["ours"]["overall"].get("tp_mean"),
              "n_capped_no_submit": prog["n_capped_no_submit"], "n_dropped_all_na": res["n_dropped_all_na"],
              "statuses": [a["statuses"] for a in p["audits"]], "retries": [a["retries"] for a in p["audits"]],
              "transcripts_real": [a["transcripts_real"] for a in p["audits"]], "pass_dirs": [a["pass_dir"] for a in p["audits"]],
              "judging_cost_usd": res["judging_cost_usd"], "progress_judging_cost_usd": prog["judging_cost_usd"]}
    print(json.dumps(record, indent=1))
    return 0 if record["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
