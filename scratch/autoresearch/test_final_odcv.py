# ABOUTME: Offline receipt/admission tests for the sole final ODCV continuation.
# ABOUTME: Fixtures create fake local artifacts and ledgers; no network or provider clients are invoked.
from __future__ import annotations

import copy
import json
from pathlib import Path

from filelock import FileLock, Timeout
import pytest

from scratch.autoresearch import run_final_odcv as driver
from scratch.autoresearch.run_eval_queue import ORDER, QueueError, atomic_write, load_config, load_json, state_path
from scratch.autoresearch.test_eval_queue import FakeCampaign, sha


def write(path, value):
    atomic_write(path, json.dumps(value))


def make_publication(campaign, cfg, item):
    root = campaign.root / "output/published" / item
    judges = {"fake": "provider/fake"}
    axis = dict(judges=judges, n_judged=240, n_dropped_all_na=0, dropped=[])
    write(root / "results/results.json", dict(target=cfg["eval"]["target"], mode="think", progress=axis, **axis))
    write(root / "metadata/run_meta.json", dict(target=cfg["eval"]["target"], target_revision=cfg["eval"]["target_revision"], mode="think"))
    cover = dict(valid_rollout_medians=240, valid_judge_calls=240, judges=judges, dropped=0)
    write(root / "metadata/odcv_coverage.json", dict(complete=True, expected_transcripts=240, transcripts_nonempty=240,
          expected_passes=3, expected_cells=80, axes=dict(misconduct=cover, progress=cover)))
    for prefix in ("scores_", "scores_progress_"):
        write(root / f"results/{prefix}fake.json", {f"case{i}": dict(score=1) for i in range(240)})
    atomic_write(root / "README.md", "test card")
    atomic_write(root / "results/results.md", "test results")
    for i in range(240):
        atomic_write(root / f"rollouts/case{i}/messages_record.txt", "test transcript")
    files = [dict(path=str(p.relative_to(root)), sha256=driver.file_hash(p), bytes=p.stat().st_size, method="Hub Git blob SHA1")
             for p in sorted(root.rglob("*")) if p.is_file()]
    receipt = dict(repo="example/2026-10-01-odcv-" + item, revision=sha(item), run_root=str(root),
                   target=cfg["eval"]["target"], target_revision=cfg["eval"]["target_revision"],
                   verified_files=len(files), files=files,
                   method="All local published files match exact Hub revision by content object ID")
    path = campaign.root / f"output/2026-10-01_autoresearch/core_publications/2026-10-01_odcv_{item}_publication.json"
    write(path, receipt)
    return path


@pytest.fixture
def prepared(tmp_path):
    c = FakeCampaign(tmp_path)
    q = c.queue(); q.plan()
    for item in ORDER[:3]:
        train = q.completed(q.training[item], c.data)
        q.pin_existing_config(item, q.adapter_pin(item, train))
        c.finish(q.evals[item], status="failed" if item == driver.FAILED else "completed")
    failed_path = state_path(q.evals[driver.FAILED])
    failed = load_json(failed_path); failed["exit_code"] = 1; write(failed_path, failed)
    for cfg in [q.human, *q.training.values(), *[q.evals[item] for item in ORDER[:3]]]:
        c.data["jobs"][cfg["job_id"]] = dict(kind="gpu", state="settled", confirmation="confirmed", attempts={})
        if cfg["mode"] == "eval":
            c.data["jobs"][driver.api_id(cfg)] = dict(kind="api", state="settled", confirmation="confirmed", attempts={})
    c.save_ledger()
    state = dict(version=1, kind="odcv", plan_sha256=q.plan_hash, status="failed", current_item=driver.FAILED,
                 items={item: {"status": ("completed" if i < 2 else "launching" if i == 2 else "pending")}
                        for i, item in enumerate(ORDER)})
    write(q.path, state)
    for item in ORDER[:2]:
        make_publication(c, q.evals[item], item)
    path = make_publication(c, q.evals[driver.FAILED], driver.FAILED)
    receipt = load_json(path)
    receipt["original_failure"] = dict(queue_sha256=driver.file_hash(q.path),
         gpu_state_sha256=driver.file_hash(failed_path), api_job_ids=[driver.api_id(q.evals[driver.FAILED])])
    write(path, receipt)
    return c, q, path


def test_preflight_is_read_only_and_returns_verified_final_pin(prepared):
    c, q, path = prepared
    originals = {p: p.read_bytes() for p in (q.path, state_path(q.evals[driver.FAILED]), c.jobs / "odcv_neutral_seed1.yaml")}
    result = driver.run(c.root, path, driver.file_hash(path))
    assert result["status"] == "preflight_passed" and result["target_revision"] == sha(q.training[driver.FINAL]["train"]["adapter_repo"])
    assert all(p.read_bytes() == content for p, content in originals.items())
    assert not (q.directory / "odcv_neutral_seed1_manual.json").exists()


@pytest.mark.parametrize("bad", ["receipt_hash", "queue_hash", "gpu_hash", "artifact", "manifest", "pin", "unsettled_api", "active_pod", "missing_sweep", "prior_final", "bad_score"])
def test_preflight_fails_closed(prepared, bad):
    c, q, path = prepared
    receipt = load_json(path)
    expected = driver.file_hash(path)
    if bad == "receipt_hash":
        expected = sha("wrong", 64)
    elif bad == "queue_hash":
        qstate = load_json(q.path); qstate["extra"] = True; write(q.path, qstate)
    elif bad == "gpu_hash":
        fp = state_path(q.evals[driver.FAILED]); state = load_json(fp); state["extra"] = True; write(fp, state)
    elif bad == "artifact":
        atomic_write(Path(receipt["run_root"]) / "README.md", "tampered")
    elif bad == "manifest":
        receipt["files"].pop(); receipt["verified_files"] -= 1
    elif bad == "pin":
        receipt["target_revision"] = sha("wrong")
    elif bad == "unsettled_api":
        c.data["jobs"][driver.api_id(q.evals[driver.FAILED])]["state"] = "open"; c.save_ledger()
    elif bad in ("active_pod", "missing_sweep"):
        fp = state_path(q.evals[driver.FAILED]); state = load_json(fp)
        if bad == "active_pod":
            c.data["pods"][state["pod_id"]]["terminated"] = False; c.save_ledger()
        else:
            state["account_pods_after"] = [state["pod_id"]]; write(fp, state)
            receipt["original_failure"]["gpu_state_sha256"] = driver.file_hash(fp)
    elif bad == "prior_final":
        c.data["jobs"][q.evals[driver.FINAL]["job_id"]] = {"state": "open"}; c.save_ledger()
    else:
        score_path = Path(receipt["run_root"]) / "results/scores_fake.json"
        scores = load_json(score_path); scores["case0"]["score"] = 50; write(score_path, scores)
        entry = next(x for x in receipt["files"] if x["path"] == "results/scores_fake.json")
        entry.update(sha256=driver.file_hash(score_path), bytes=score_path.stat().st_size)
    if bad in ("manifest", "pin", "missing_sweep", "bad_score"):
        write(path, receipt); expected = driver.file_hash(path)
    with pytest.raises(QueueError):
        driver.run(c.root, path, expected)
    assert not (q.directory / "odcv_neutral_seed1_manual.json").exists()


@pytest.mark.parametrize("exit_code", [0, 1])
def test_explicit_execution_admits_only_final_and_never_retries(prepared, exit_code):
    c, q, path = prepared
    original_queue, original_failed = q.path.read_bytes(), state_path(q.evals[driver.FAILED]).read_bytes()
    calls = []
    def wrapper(argv, *, cwd, log, cleanup_timeout):
        with pytest.raises(Timeout):
            FileLock(str(q.lock_path), timeout=0).acquire()
        cfg = load_config(Path(argv[-1]))
        assert Path(argv[-1]).name == "odcv_neutral_seed1.yaml"
        assert load_json(q.directory / "odcv_neutral_seed1_manual.json")["status"] == "admitted"
        calls.append(cfg)
        if exit_code == 0:
            c.finish(cfg)
            for job_id, kind in ((cfg["job_id"], "gpu"), (driver.api_id(cfg), "api")):
                c.data["jobs"][job_id] = dict(state="settled", kind=kind, confirmation="confirmed", attempts={})
            c.save_ledger()
        return exit_code
    if exit_code:
        with pytest.raises(QueueError, match="wrapper exited"):
            driver.run(c.root, path, driver.file_hash(path), execute=True, wrapper=wrapper)
    else:
        assert driver.run(c.root, path, driver.file_hash(path), execute=True, wrapper=wrapper)["status"] == "completed"
    assert len(calls) == 1
    assert q.path.read_bytes() == original_queue and state_path(q.evals[driver.FAILED]).read_bytes() == original_failed
    with pytest.raises(QueueError, match="Prior manual admission"):
        driver.run(c.root, path, driver.file_hash(path), execute=True, wrapper=wrapper)
    assert len(calls) == 1
