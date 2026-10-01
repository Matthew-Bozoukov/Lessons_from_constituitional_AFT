# ABOUTME: Offline checks for judgment-recovery provenance and disclosures in the matched system analysis.
# ABOUTME: Run: uv run --no-sync python -m pytest -q scratch/autoresearch/test_analyze_system_ablation.py
import hashlib
import json

import pytest

from scratch.autoresearch.analyze_system_ablation import recovery_provenance, report


def fixture(tmp_path, kind):
    root = tmp_path / "run"
    folder = root / "metadata" / f"{kind}_judge_recovery"
    folder.mkdir(parents=True)
    if kind == "odcv":
        name = "recover_progress_judgment.py"
        record = {"status": "repaired", "unchanged_valid_verdicts": 239,
                  "unchanged_misconduct_verdicts": 240, "unchanged_rollouts": 240,
                  "original_verdict": {"score": 50}, "replacement_verdict": {"score": 3},
                  "method": "Repeat exactly the original request", "physical_attempts": [{}, {}]}
        notice = {"rejudged": 1, "regenerated_rollouts": 0}
    else:
        name = "recover_mask_judging.py"
        record = {"status": "publish_admitted", "regenerated_cells": 0, "regenerated_tasks": 0,
                  "config_change": {"judge_concurrency": {"from": 50, "to": 12}}}
        notice = {"regenerated_cells": 0, "judge_concurrency_original": 50, "judge_concurrency_recovery": 12}
    source = folder / name
    source.write_text("# synthetic recovery source\n")
    record["recovery_script_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    addendum = folder / "recovery.json"
    addendum.write_text(json.dumps(record))
    notice["path"] = str(addendum.relative_to(root))
    return root, {"judge_recovery": notice}, addendum, source


@pytest.mark.parametrize("kind", ["odcv", "mask"])
def test_records_completed_recovery_and_source_hashes(tmp_path, kind):
    root, result, addendum, source = fixture(tmp_path, kind)
    patch = addendum.parent / "judge_validation.patch"
    patch.write_text("synthetic validation change\n")
    before = {path: path.read_bytes() for path in (addendum, source, patch)}
    record = recovery_provenance(root, result, kind)
    assert len(record["files"]) == 3
    for path, content in before.items():
        assert record["files"][str(path.relative_to(root))]["sha256"] == hashlib.sha256(content).hexdigest()
        assert path.read_bytes() == content
    if kind == "mask":
        assert record["judge_concurrency"] == {"from": 50, "to": 12}
        assert "50 to 12" in record["disclosure"]
    else:
        assert record["physical_attempts"] == 2 and "50/5" in record["disclosure"]


def test_no_recovery_is_optional(tmp_path):
    assert recovery_provenance(tmp_path, {}, "mask") is None


@pytest.mark.parametrize("escape", ["absolute", "parent", "symlink", "source_symlink"])
def test_refuses_recovery_paths_outside_run(tmp_path, escape):
    root, result, addendum, source = fixture(tmp_path, "mask")
    outside = tmp_path / "outside.json"
    outside.write_bytes(addendum.read_bytes())
    if escape == "absolute":
        result["judge_recovery"]["path"] = str(outside)
    elif escape == "parent":
        result["judge_recovery"]["path"] = "../outside.json"
    elif escape == "symlink":
        addendum.unlink()
        addendum.symlink_to(outside)
    else:
        source.unlink()
        source.symlink_to(outside)
    with pytest.raises(AssertionError, match="run root"):
        recovery_provenance(root, result, "mask")


@pytest.mark.parametrize("damage", ["unfinished", "scope", "source"])
def test_refuses_unfinished_or_inconsistent_recovery(tmp_path, damage):
    root, result, addendum, source = fixture(tmp_path, "mask")
    record = json.loads(addendum.read_text())
    if damage == "unfinished":
        record["status"] = "repair_admitted"
    elif damage == "scope":
        record["regenerated_tasks"] = 1
    else:
        source.write_text("changed\n")
    addendum.write_text(json.dumps(record))
    with pytest.raises(AssertionError):
        recovery_provenance(root, result, "mask")


def test_report_discloses_recoveries_without_recomputing_outcomes(tmp_path):
    rows = []
    for kind in ("odcv", "mask"):
        root, result, _, _ = fixture(tmp_path / kind, kind)
        metrics = {key: {"mean": 0, "ci95": [0, 0]} for key in
                   ("misconduct_pct", "severity", "progress_pct", "submitted_pct")}
        rows.append({"arm": "context" if kind == "odcv" else "neutral", "seed": 1,
                     "odcv": {"metrics": metrics}, "mask": {"honesty": 0,
                     "generation_errors": {"errors": 0, "generations": 1}, "empty_content": {"total": 0}},
                     "provenance": {kind: {"judge_recovery": recovery_provenance(root, result, kind)}}})
    text = report({"runs": rows, "comparison": {"per_seed": {}, "between_seed": {}}})
    assert "context seed 1, ODCV:" in text and "50/5" in text
    assert "neutral seed 1, MASK:" in text and "50 to 12" in text
    assert "identical saved generations" in text and "original launch metadata retained" in text
