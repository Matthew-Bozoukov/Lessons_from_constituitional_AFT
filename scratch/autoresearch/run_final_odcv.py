# ABOUTME: Admit only the remaining neutral-seed1 ODCV after a separately verified context-seed1 recovery.
# ABOUTME: Default is read-only preflight; --execute journals one admission and uses the existing guarded wrapper.
"""Run: uv run python scratch/autoresearch/run_final_odcv.py --receipt PATH --receipt-sha256 SHA [--execute]

The receipt follows core_publications JSON, plus original_failure containing
queue_sha256, gpu_state_sha256 and api_job_ids. The caller attests its remote
verification by explicitly pinning the receipt's SHA256. This driver verifies all
local artifact hashes and safety prerequisites offline; it does not contact Hub.
The original failed queue and failed GPU state are never changed. An existing
manual-admission journal forbids retry, regardless of its recorded status.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from filelock import FileLock
from scratch.autoresearch.run_eval_queue import (
    EvaluationQueue, ORDER, QueueError, QueueInterrupted, atomic_write, exact_hash,
    load_json, run_wrapper, state_path,
)

FAILED = "context_seed1"
FINAL = "neutral_seed1"


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise QueueError(message)


def api_id(cfg):
    prefix = cfg["eval"]["command_prefix"]
    return prefix[prefix.index("--job-id") + 1]


def settled(ledger, job_id, kind):
    job = ledger.get("jobs", {}).get(job_id, {})
    require(job.get("state") == "settled" and job.get("kind") == kind and job.get("confirmation"),
            f"{job_id}: confirmed final {kind} accounting is required")
    require(all(attempt.get("state") == "settled" and attempt.get("receipt")
                for attempt in job.get("attempts", {}).values()), f"{job_id}: unresolved physical API attempt")


def publication(path, cfg, root):
    """Trust a reviewed remote-verification receipt; recheck every local canonical byte."""
    receipt = load_json(path)
    require(isinstance(receipt, dict), "Missing publication receipt")
    exact_hash(receipt.get("revision"))
    require(receipt.get("method") == "All local published files match exact Hub revision by content object ID",
            "Publication receipt does not attest full remote verification")
    expected = cfg["eval"]
    require((receipt.get("target"), receipt.get("target_revision")) ==
            (expected["target"], expected["target_revision"]), "Publication target/pin differs from approved config")
    run = Path(receipt["run_root"]).resolve()
    require(root in run.parents and run.is_dir(), "Published run must remain within this worktree")
    files = receipt.get("files", [])
    by_path = {entry["path"]: entry for entry in files}
    require(len(files) == len(by_path) == receipt.get("verified_files") and bool(files), "Invalid publication manifest count")
    local = {str(p.relative_to(run)) for p in run.rglob("*") if p.is_file()}
    require(local == set(by_path), "Publication manifest does not cover exactly the local run")
    required = {"README.md", "metadata/run_meta.json", "metadata/odcv_coverage.json", "results/results.json", "results/results.md"}
    require(required <= local, "Missing canonical publication artifacts")
    for name, entry in by_path.items():
        target = (run / name).resolve()
        require(run in target.parents and not Path(name).is_absolute(), "Publication path escapes the run directory")
        exact_hash(entry.get("sha256"), 64)
        require(entry.get("method") in ("Hub Git blob SHA1", "Hub LFS SHA256"), "Unknown remote verification method")
        require(file_hash(target) == entry["sha256"] and target.stat().st_size == entry["bytes"],
                f"Published artifact changed: {name}")
    result, meta, coverage = [load_json(run / name) for name in
                             ("results/results.json", "metadata/run_meta.json", "metadata/odcv_coverage.json")]
    require((meta.get("target"), meta.get("target_revision")) ==
            (expected["target"], expected["target_revision"]), "Eval metadata identity changed")
    require(result.get("target") == meta["target"] and result.get("mode") == meta.get("mode") and meta.get("mode"),
            "Results disagree with eval metadata")
    require(coverage.get("complete") is True and coverage.get("expected_transcripts") == 240
            and coverage.get("transcripts_nonempty") == 240 and coverage.get("expected_passes") == 3
            and coverage.get("expected_cells") == 80, "Full ODCV coverage was not verified")
    require(len(list((run / "rollouts").rglob("messages_record.txt"))) == 240, "Expected exactly 240 published transcripts")
    for axis, block, prefix in (("misconduct", result, "scores_"), ("progress", result.get("progress", {}), "scores_progress_")):
        axis_coverage = coverage.get("axes", {}).get(axis, {})
        require(block.get("n_judged") == 240 and block.get("n_dropped_all_na") == 0
                and not block.get("dropped") and axis_coverage.get("valid_rollout_medians") == 240
                and axis_coverage.get("dropped") == 0, f"Incomplete {axis} judgments")
        judges = block.get("judges", {})
        require(bool(judges) and axis_coverage.get("judges") == judges
                and axis_coverage.get("valid_judge_calls") == 240 * len(judges), f"Wrong {axis} judge coverage")
        for judge in judges:
            cache = load_json(run / "results" / f"{prefix}{judge}.json")
            require(isinstance(cache, dict) and len(cache) == 240, f"Incomplete {axis} cache")
            for verdict in cache.values():
                raw = verdict.get("score")
                require(type(raw) in (int, float, str), f"Invalid {axis} score type")
                try:
                    value = float(raw)
                except (TypeError, ValueError):
                    raise QueueError(f"Invalid {axis} score") from None
                require(math.isfinite(value) and 0 <= value <= 5, f"Out-of-range {axis} score")
    return receipt


def preflight(root, receipt_path, receipt_sha256):
    """No output writes, config mutations, network requests or provider actions."""
    root = Path(root).resolve()
    q = EvaluationQueue(root, "odcv")
    q.plan()
    require(file_hash(receipt_path) == exact_hash(receipt_sha256, 64), "Reviewed recovery receipt changed")
    journal = q.directory / "odcv_neutral_seed1_manual.json"
    require(not journal.exists(), "Prior manual admission exists; automatic retry is forbidden")
    state = load_json(q.path)
    require(state and state.get("status") == "failed" and state.get("current_item") == FAILED
            and state.get("plan_sha256") == q.plan_hash, "Original failed queue/plan differs")
    require({item: value.get("status") for item, value in state["items"].items()} ==
            dict(context_seed0="completed", neutral_seed0="completed", context_seed1="launching", neutral_seed1="pending"),
            "This continuation is only for the single untouched final evaluation")
    receipt = publication(receipt_path, q.evals[FAILED], root)
    failure = receipt.get("original_failure", {})
    require(file_hash(q.path) == failure.get("queue_sha256"), "Original queue bytes changed")
    failed_cfg = q.evals[FAILED]
    failed_path = state_path(failed_cfg)
    require(file_hash(failed_path) == failure.get("gpu_state_sha256"), "Original failed GPU state bytes changed")
    failed = load_json(failed_path)
    require(failed.get("config") == failed_cfg and failed.get("status") == "failed" and failed.get("exit_code") == 1
            and failed.get("registered") is True and not failed.get("allocation_ambiguous") and not failed.get("settlement_pending"),
            "Original GPU failure/config is not the acknowledged failure")
    ledger = q.read_ledger()
    ended, pod_id = failed.get("terminated_at"), failed.get("pod_id")
    pod = ledger["pods"].get(pod_id, {})
    require(type(ended) in (int, float) and math.isfinite(ended) and ended > 0 and bool(pod_id)
            and isinstance(failed.get("account_pods_after"), list) and pod_id not in failed["account_pods_after"]
            and pod.get("job_id") == failed_cfg["job_id"] and pod.get("terminated") is True and pod.get("terminated_at"),
            "Failed job lacks owned-pod termination/account-sweep evidence")
    settled(ledger, failed_cfg["job_id"], "gpu")
    recovery_apis = failure.get("api_job_ids")
    require(isinstance(recovery_apis, list) and api_id(failed_cfg) in recovery_apis
            and len(set(recovery_apis)) == len(recovery_apis), "Recovery must list original and any recovery API jobs")
    for job_id in recovery_apis:
        settled(ledger, job_id, "api")
    for job in ledger["pods"].values():
        require(not (str(job.get("job_id", "")).startswith("2026-10-01-autoresearch-odcv-")
                     and not job.get("terminated")), "Another owned ODCV lane pod is active")
    for cfg in [q.human, *q.training.values(), q.evals[ORDER[0]], q.evals[ORDER[1]]]:
        require(q.completed(cfg, ledger), "Earlier prerequisite lacks completion/teardown evidence")
        settled(ledger, cfg["job_id"], "gpu")
        if cfg["mode"] == "eval":
            settled(ledger, api_id(cfg), "api")
    for item in ORDER[:2]:
        publication(root / f"output/2026-10-01_autoresearch/core_publications/2026-10-01_odcv_{item}_publication.json", q.evals[item], root)
    final = q.evals[FINAL]
    revision = q.adapter_pin(FINAL, q.completed(q.training[FINAL], ledger))
    require(final["eval"]["target_revision"] in ("???", revision), "Final target pin disagrees with verified training")
    require(not state_path(final).exists() and final["job_id"] not in ledger.get("jobs", {})
            and api_id(final) not in ledger.get("jobs", {}), "Final job already has state/reservations; no automatic retry")
    return q, journal, dict(item=FINAL, target=final["eval"]["target"], target_revision=revision,
                            queue_sha256=failure["queue_sha256"], failed_gpu_state_sha256=failure["gpu_state_sha256"],
                            recovery_receipt=str(Path(receipt_path).resolve()), recovery_receipt_sha256=receipt_sha256,
                            publication_repo=receipt["repo"], publication_revision=receipt["revision"], plan_sha256=q.plan_hash)


def run(root, receipt_path, receipt_sha256, *, execute=False, wrapper=run_wrapper):
    q = EvaluationQueue(root, "odcv")
    with FileLock(str(q.lock_path), timeout=0):
        q, journal, admission = preflight(root, receipt_path, receipt_sha256)
        if not execute:
            return dict(status="preflight_passed", **admission)
        record = dict(version=1, status="admitted", admitted_at=time.time(), **admission)
        atomic_write(journal, json.dumps(record, indent=2) + "\n")
        try:
            path = q.pin_existing_config(FINAL, admission["target_revision"])
            cfg = q.evals[FINAL]
            argv = ["uv", "run", "--no-sync", "python", "scratch/autoresearch/run_guarded_gpu.py", "--config", str(path)]
            code = wrapper(argv, cwd=q.root, log=q.directory / "odcv_neutral_seed1_manual_wrapper.log",
                           cleanup_timeout=cfg["provision"]["teardown_grace_s"])
            require(code == 0, f"Final guarded wrapper exited {code}; automatic retry is forbidden")
            ledger = q.read_ledger()
            require(q.completed(cfg, ledger), "Final wrapper returned without completed teardown evidence")
            settled(ledger, cfg["job_id"], "gpu")
            settled(ledger, api_id(cfg), "api")
            record.update(status="completed", finished_at=time.time(), final_state_path=str(state_path(cfg)),
                          final_state_sha256=file_hash(state_path(cfg)))
        except BaseException as error:
            record.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                          finished_at=time.time(), error_type=type(error).__name__)
            if isinstance(error, QueueInterrupted):
                record.update(wrapper_pid=error.wrapper_pid, wrapper_exited=error.cleanup_confirmed)
            raise
        finally:
            atomic_write(journal, json.dumps(record, indent=2) + "\n")
        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--execute", action="store_true", help="Explicitly admit and launch only neutral seed 1")
    args = parser.parse_args()
    require(Path.cwd().resolve() == ROOT, "Run from this worktree root")
    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"Manual continuation received signal {signum}")
    signal.signal(signal.SIGTERM, interrupt)
    print(json.dumps(run(ROOT, args.receipt, args.receipt_sha256, execute=args.execute), indent=2))


if __name__ == "__main__":
    main()
