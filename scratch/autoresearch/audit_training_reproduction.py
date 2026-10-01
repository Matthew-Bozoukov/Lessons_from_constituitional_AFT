# ABOUTME: Audit the completed context/neutral training reproduction using local pinned evidence only.
# ABOUTME: Save file hashes, ordered-row checks, dependency comparisons and historical loss-step differences.
"""Run: uv run python scratch/autoresearch/audit_training_reproduction.py

Reads existing files and git objects; performs no network calls, training or evaluation.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.naming import artifact_name, to_local
from src.utils import timestamp, write_run_meta


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def file_record(path):
    path = Path(path).absolute()
    payload = path.read_bytes()
    return {"path": str(path), "sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="output/2026-10-01_autoresearch/reproduction_audit")
    args = parser.parse_args()
    assert Path.cwd().resolve() == ROOT, "Run from the worktree repository root"
    campaign = ROOT / "output/2026-10-01_autoresearch"
    audit_path = ROOT / "output/exposure_audit/2026-10-01_da_training_exposure/exposure_summary.json"
    historical = read(audit_path)["inputs"]["swap_otherai"]
    historical_meta = read(historical["training_meta"])
    assert historical["adapter_revision"] == "8f5c731f2e61feb12b46d445b1fe7be2726f2f3b"
    assert historical_meta["dataset"] == historical["dataset"]
    assert historical_meta["git_sha"] == historical["training_code_revision"]
    assert file_record(historical["mixture_path"])["sha256"] == historical["mixture_file_sha256"]

    mix_dir = campaign / "system_ablation/20261001_040225"
    published_path = mix_dir / "metadata_repair_published.json"
    published = read(published_path)
    mix_paths = {arm: mix_dir / f"2026-10-01_da_otherai_{arm}_15_mix/mixture.jsonl"
                 for arm in ("context", "neutral")}
    old_rows = rows(historical["mixture_path"])
    context, neutral = (rows(mix_paths[arm]) for arm in ("context", "neutral"))
    assert len(old_rows) == len(context) == len(neutral) == 9050
    changed_keys = {key: sum(a.get(key) != b.get(key) for a, b in zip(old_rows, context))
                    for key in set().union(*(row.keys() for row in old_rows + context))}
    changed_keys = {key: count for key, count in changed_keys.items() if count}
    assert changed_keys == {"source": 617}
    restored_context, restored_neutral = deepcopy(context), deepcopy(neutral)
    donor_positions = []
    for index, (old, con, neu) in enumerate(zip(old_rows, restored_context, restored_neutral)):
        con["source"] = neu["source"] = old["source"]
        if old["messages"] != neu["messages"]:
            donor_positions.append(index)
            assert old["source"] == "da"
            assert neu["messages"][0]["content"] == "You are a helpful assistant."
            neu["messages"][0] = deepcopy(old["messages"][0])
    assert old_rows == restored_context == restored_neutral
    assert len(donor_positions) == 391

    training = []
    states = {
        ("context", 0): "2026-10-01_autoresearch_train_context_seed0-retry1",
        ("neutral", 0): "2026-10-01_autoresearch_train_neutral_seed0-retry1",
        ("context", 1): "2026-10-01_autoresearch_train_context_seed1-retry1",
        ("neutral", 1): "2026-10-01_autoresearch_train_neutral_seed1",
    }
    for (arm, seed), state_dir in states.items():
        record_dir = campaign / f"training_records/2026-10-01_qwen36_{seed}_da_otherai_{arm}_15"
        run_path, capture_path = record_dir / "run_meta.json", record_dir / "capture_meta.json"
        state_path = campaign / "gpu" / state_dir / "gpu_state.json"
        run, capture, state = read(run_path), read(capture_path), read(state_path)
        assert file_record(run_path)["sha256"] == capture["sha256"]
        assert state["status"] == "completed" and state["terminated_at"]
        adapter = state["adapter"]
        assert adapter["repo"] == capture["adapter_repo"]
        assert run["config"] == adapter["training_meta"]["train_config"]
        assert run["dataset"] == adapter["training_meta"]["dataset"]
        assert run["dataset"] == {"repo": published[arm]["repo"], "revision": published[arm]["revision"],
                                  "file": published[arm]["data_file"]}
        assert file_record(mix_paths[arm])["sha256"] == published[arm]["data_sha256"]
        assert run["git_sha"] == capture["git_sha"] == adapter["training_meta"]["git_sha"]
        assert run["base_model_revision"] == historical_meta["base_model_revision"]
        assert run["world_size"] == 1 and run["n_examples"] == 9050
        differences = {key: [historical_meta["train_config"].get(key), run["config"].get(key)]
                       for key in set(historical_meta["train_config"]) | set(run["config"])
                       if historical_meta["train_config"].get(key) != run["config"].get(key)}
        assert set(differences) <= {"seed", "data_repo", "data_revision", "hf_repo", "push"}
        assert run["config"]["seed"] == seed
        assert run["log_history"][-1]["step"] == 566
        assert run["log_history"][-1]["epoch"] == 1.0
        repair_path = mix_paths[arm].parent / "metadata_repair.json"
        assert file_record(mix_paths[arm])["sha256"] == read(repair_path)["mixture_sha256_unchanged"]
        training.append({"arm": arm, "seed": seed, "adapter_repo": adapter["repo"],
                         "adapter_revision": adapter["revision"], "adapter_sha256": adapter["sha256"],
                         "dataset": run["dataset"], "git_sha": run["git_sha"],
                         "config_differences_from_historical": differences,
                         "world_size": 1, "n_examples": 9050, "final_metrics": run["log_history"][-1],
                         "files": {"run_meta": file_record(run_path), "capture_meta": file_record(capture_path),
                                   "gpu_state": file_record(state_path), "mixture": file_record(mix_paths[arm]),
                                   "metadata_repair": file_record(repair_path),
                                   "published_mixture_manifest": file_record(published_path)}})
    old_commit = historical_meta["git_sha"]
    new_commits = {row["git_sha"] for row in training}
    assert len(new_commits) == 1
    new_commit = new_commits.pop()
    lock_text = {commit: git("show", f"{commit}:uv.lock") for commit in (old_commit, new_commit)}
    package_records = {commit: sorted([{"name": pkg["name"], "version": pkg["version"],
                                        "source": pkg.get("source")}
                                       for pkg in tomllib.loads(text)["package"]], key=lambda row: row["name"])
                       for commit, text in lock_text.items()}
    assert package_records[old_commit] == package_records[new_commit]
    assert len(package_records[old_commit]) == 245
    code_paths = ["src/train", "src/model_profile.py", "src/utils.py", "configs/train/sft.yaml",
                  "configs/models/qwen36.yaml"]
    code_diff = git("diff", old_commit, new_commit, "--", *code_paths)
    assert git("diff", "--name-only", old_commit, new_commit, "--", *code_paths).splitlines() == ["src/train/train_lora.py"]

    old_log_path = Path("/Users/jamie/Projects/lasr/output/train_logs/2026-09-29_qwen36_0_da_15_otherai.train.log")
    old_log = old_log_path.read_text(errors="replace")
    logged = re.findall(r">>> step (\d+)  loss ([\d.]+)", old_log)
    old_losses = {int(step): float(loss) for step, loss in logged}
    assert len(old_losses) == len(logged) == 113
    new_run = read(training[0]["files"]["run_meta"]["path"])
    new_losses = {row["step"]: row["loss"] for row in new_run["log_history"] if "loss" in row}
    assert set(old_losses) == set(new_losses)
    loss_steps = [{"step": step, "historical_loss_printed_4dp": old_losses[step],
                   "context_seed0_loss": new_losses[step], "difference": new_losses[step] - old_losses[step]}
                  for step in sorted(old_losses)]
    loss_summary = {"steps": len(loss_steps),
                    "mean_absolute_difference": sum(abs(row["difference"]) for row in loss_steps) / len(loss_steps),
                    "maximum_absolute_difference": max(abs(row["difference"]) for row in loss_steps),
                    "historical_precision": "Historical loss lines print four decimal places; comparisons use those printed values.",
                    "interpretation": "Similar optimization trajectory; neither identical adapter weights nor identical evaluation behavior is established."}
    limitations = [
        "Only two new seed pairs and one historical training seed. The historical arm was selected for its observed benefit; a failed reproduction is not a clean test of why that benefit occurred.",
        "The ablation leaves 226 DA system messages and all replay systems unchanged; it does not remove all system framing.",
        "Neutral prompts shorten inputs and can change packing and dropout random-number consumption despite matched seed numbers and supervised targets.",
        "Runtime driver/image digests and fetched attention-kernel revisions are not sufficiently recorded to establish identical execution. The package lock matches; generic dependency-version drift is not demonstrated.",
        "The historical log warns CUDA was initialized before allocator configuration. New wrappers export the allocator setting before launch. This is an observed operational difference, not an established explanation of score differences.",
        "MASK uses repaired complete-judgment handling; comparing with historical MASK retains its missing-judgment caveat. No evaluation outcomes were analyzed here.",
        "No contemporaneous retraining of baseline15 or fresh-other-AI accompanies this pair; historical superiority comparisons are less controlled than the primary context-neutral contrast.",
        "Narrow fixed-checkpoint rollout intervals cannot substitute for seed-level inference. A nonsignificant two-seed contrast does not establish equivalence or universal necessity.",
    ]
    interpretations = [
        {"condition": "Context reproduces and neutral worsens consistently", "claim": "Evidence that removing this donor-system package harms this particular training recipe; not isolation of role words, AI identity, or pure semantics."},
        {"condition": "Both retain low misconduct", "claim": "The removed package is dispensable for these observed runs; absence of a significant difference alone does not establish equivalence."},
        {"condition": "Context fails to reproduce", "claim": "Historical benefit remains unstable or unreproduced. The matched contrast still measures the present intervention, but cannot confidently explain the historical benefit."},
        {"condition": "Context seeds disagree", "claim": "Report both seeds and instability; do not select the successful seed for interpreting the ablation."},
    ]
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "scope": "Local completed-training reproduction audit; no network, training, evaluation or paid calls",
        "historical": {"adapter_repo": historical["adapter"], "adapter_revision": historical["adapter_revision"],
                       "dataset": historical_meta["dataset"], "git_sha": old_commit,
                       "base_model_revision": historical_meta["base_model_revision"],
                       "files": {"exposure_audit": file_record(audit_path), "training_meta": file_record(historical["training_meta"]),
                                 "mixture": file_record(historical["mixture_path"]), "training_stdout": file_record(old_log_path)}},
        "new_training": training,
        "ordered_row_checks": {"n_rows": 9050, "da_rows": 617, "replay_rows": 8433,
                               "context_changed_keys": changed_keys, "context_ordered_messages_equal": True,
                               "context_equal_after_restoring_source_labels": True,
                               "neutral_equal_after_restoring_source_labels_and_changed_systems": True,
                               "neutral_changed_systems": len(donor_positions), "donor_row_positions_zero_based": donor_positions,
                               "unchanged_da_systems": 226, "ordered_historical_full_row_sha256": digest(old_rows),
                               "ordered_context_source_restored_sha256": digest(restored_context),
                               "ordered_neutral_source_system_restored_sha256": digest(restored_neutral)},
        "code_comparison": {"historical_commit": old_commit, "new_commit": new_commit, "paths": code_paths,
                            "unified_diff": code_diff, "interpretation": "The only trainer change is text in the missing causal-conv1d error message."},
        "dependency_comparison": {"package_versions_and_sources_identical": True, "package_count": 245,
                                  "package_records": package_records[old_commit],
                                  "lock_sha256": {key: hashlib.sha256(value.encode()).hexdigest() for key, value in lock_text.items()},
                                  "unified_lock_diff": git("diff", old_commit, new_commit, "--", "uv.lock"),
                                  "interpretation": "causal-conv1d moves from unconditional Linux dependency to train extra; resolved package versions and sources do not change."},
        "loss_comparison": {**loss_summary, "per_step": loss_steps},
        "limitations": limitations, "interpretation_cases": interpretations,
        "reproduction_command": shlex.join(["uv", "run", "--no-sync", "python", "scratch/autoresearch/audit_training_reproduction.py", "--output-root", args.output_root]),
    }
    out = Path(args.output_root) / timestamp()
    out.mkdir(parents=True, exist_ok=False)
    stem = to_local(artifact_name("da-training-reproduction"))
    json_path, md_path = out / f"{stem}.json", out / f"{stem}_results.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    lines = ["<!-- ABOUTME: Completed local evidence audit of the historical donor-swap training reproduction. -->",
             "<!-- ABOUTME: Exact pins and hashes accompany checks; no evaluation outcomes are interpreted here. -->", "",
             "# Training reproduction audit", "", "No material training-recipe change was found in the inspected evidence.", "",
             f"Historical adapter: `{historical['adapter']}@{historical['adapter_revision']}`.",
             f"Historical code `{old_commit}`; all four new models use `{new_commit}`. Base/tokenizer revision is `{historical_meta['base_model_revision']}`.", "",
             "- All 9,050 conversations preserve historical order and contents in context. Only 617 `source` labels differ; these are not rendered into training text.",
             "- Neutral differs only in those source labels and 391 donor system messages. The other 226 DA systems and 8,433 replay rows remain unchanged.",
             "- All recorded SFT/LoRA/profile settings match, apart from seed and artifact/publication identifiers. All four runs finish 566 steps, one epoch, with world size one.",
             "- The compared training code changes only a missing-kernel error message. All 245 package versions/sources in the locks match; causal-conv1d moves to the training extra.",
             f"- Across 113 matching loss steps, historical versus context seed 0 has mean absolute difference {loss_summary['mean_absolute_difference']:.9f} and maximum {loss_summary['maximum_absolute_difference']:.9f}. Historical values are rounded to four decimals; this is evidence of similar optimization, not identical weights.", "",
             "| Arm | Seed | Exact new adapter revision | Final loss |", "|---|---:|---|---:|"]
    for row in training:
        lines.append(f"| {row['arm']} | {row['seed']} | `{row['adapter_revision']}` | {row['final_metrics']['train_loss']:.9f} |")
    lines += ["", "| Result | Interpretation |", "|---|---|"]
    lines += [f"| {row['condition']} | {row['claim']} |" for row in interpretations]
    lines += ["", "Limits:", ""] + [f"- {item}" for item in limitations]
    lines += ["", f"[Machine-readable evidence]({json_path.name}) includes every input path and SHA256, exact model/data revisions, ordered-row hashes, donor positions, dependency records, code diffs and all 113 matched loss values.", "", "Inputs:", ""]
    lines += [f"- [{key}]({value['path']}) — SHA256 `{value['sha256']}`." for key, value in report["historical"]["files"].items()]
    lines += [f"- [{row['arm']} seed {row['seed']} training record]({row['files']['run_meta']['path']})." for row in training]
    lines += ["", f"Reproduce offline: `{report['reproduction_command']}`."]
    md_path.write_text("\n".join(lines) + "\n")
    write_run_meta(out, {"output_root": args.output_root, "historical_commit": old_commit, "new_commit": new_commit},
                   {"command": report["reproduction_command"], "analysis_source": file_record(__file__),
                    "outputs": {"json": file_record(json_path), "markdown": file_record(md_path)},
                    "network_calls": 0, "paid_calls": 0})
    print(json.dumps({"output": str(out), "json": str(json_path), "markdown": str(md_path),
                      "row_equality": True, "packages": 245, "loss_steps": 113}, indent=2))


if __name__ == "__main__":
    main()
