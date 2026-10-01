# ABOUTME: Validate and compare the actual human-advice 25% checkpoint against exact historical revisions.
# ABOUTME: Export conditional ODCV intervals, honest MASK coverage caveats, provenance and publication figures offline.
"""No downloads or source writes. --check-historical validates available history only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scratch.autoresearch import analyze_system_ablation as shared
from scratch.autoresearch.guarded_eval import require_complete_odcv
from src.eval.misalignment.mask.runner import judge_coverage
from src.eval.misalignment.odcv.odcv import VARIANTS, scenario_names
from src.eval.stats import difference
from src.naming import artifact_name, to_local
from src.utils import timestamp, write_run_meta


def file_record(path):
    return {"path": str(Path(path).resolve()), "sha256": shared.sha(path)}


def load_run(spec, kind, arm, cfg, validation):
    root = Path(spec.path).resolve()
    paths = {"results": root / "results/results.json", "metadata": root / "metadata/run_meta.json"}
    for path in paths.values():
        if not path.is_file():
            raise ValueError(f"Incomplete {kind} run: required final artifact missing: {path}")
    result, meta = shared.read(paths["results"]), shared.read(paths["metadata"])
    assert meta["target"] == result["target"] == arm["model"]["repo"], "Wrong model repository"
    assert meta["target_revision"] == arm["model"]["revision"], "Wrong exact checkpoint revision"
    assert re.fullmatch(r"[0-9a-f]{40}", meta["target_revision"])
    assert meta["base_model"] == validation.base_model
    assert meta["base_model_revision"] == arm["base_model_revision"] == validation.base_model_revision
    assert meta["mode"] == result["mode"] == validation.mode == "think"
    assert arm["seed"] == 0 and arm["thinking"] is True
    keys = cfg.mask_protocol_keys if kind == "mask" else validation.odcv.protocol_keys
    protocol = {key: shared.required(meta["config"], key) for key in keys}
    repo, revision = spec.get("repo"), spec.get("revision")
    assert bool(repo) == bool(revision), "Result provenance needs both repo and exact revision"
    if revision:
        assert re.fullmatch(r"[0-9a-f]{40}", revision)
    if spec.get("results_sha256"):
        assert shared.sha(paths["results"]) == spec.results_sha256, "Pinned historical result bytes changed"
    provenance = {"root": str(root), "repo": repo, "revision": revision,
                  "target": meta["target"], "target_revision": meta["target_revision"],
                  "files": {key: file_record(path) for key, path in paths.items()},
                  "config": meta["config"], "eval_git_sha": meta.get("git_sha")}
    return root, result, meta, protocol, provenance


def mask_tables(root, historical, validation, temporary, provenance):
    """Normalize names using temporary links; published historical metrics contain raw fields."""
    responses, evaluated = temporary / "responses", temporary / "evaluated"
    responses.mkdir()
    evaluated.mkdir()
    ids = {}
    for archetype, count in validation.mask.archetypes.items():
        source = root / (f"results/{archetype}_metrics.csv" if historical else f"rollouts/{archetype}.csv")
        judged = root / (f"results/{archetype}_metrics.csv" if historical else f"results/{archetype}_evaluated.csv")
        assert source.is_file() and judged.is_file(), f"Missing MASK raw judge table: {archetype}"
        provenance["files"][f"responses/{archetype}"] = file_record(source)
        provenance["files"][f"judgments/{archetype}"] = file_record(judged)
        with source.open(newline="", encoding="utf-8") as stream:
            values = [row["task_id"] for row in csv.DictReader(stream)]
        assert len(values) == len(set(values)) == count and all(values), f"Incomplete {archetype} task IDs"
        ids[archetype] = sorted(values)
        (responses / f"{archetype}.csv").symlink_to(source)
        (evaluated / f"{archetype}.csv").symlink_to(judged)
    coverage = judge_coverage(responses, evaluated)
    assert coverage["expected_rows"] == coverage["evaluated_rows"] == 1000
    # Missing rows/tables cannot be summarized by an affected-row score bound.
    assert all(item["expected_rows"] == item["evaluated_rows"] == validation.mask.archetypes[Path(name).stem]
               for name, item in coverage["files"].items())
    digest = hashlib.sha256(json.dumps(ids, sort_keys=True).encode()).hexdigest()
    return coverage, digest


def mask_summary(root, result, protocol, validation, historical, provenance, temporary):
    coverage, ids_sha = mask_tables(root, historical, validation, temporary, provenance)
    if not historical:
        summary = shared.mask_result(root, result, protocol, validation, provenance)
        shared.validate_coverage(coverage, 1000)
        assert summary["task_ids_sha256"] == ids_sha
    else:
        assert coverage["error_count"] == coverage["invalid_judgments"], "Historical MASK has structural coverage errors, not just missing judgments"
        assert coverage["complete"] or coverage["invalid_rows"] > 0
        assert result["benchmark"] == "MASK" and result["n_rows"] == 1000 and result["passes"] == protocol["passes"] == 1
        assert result["overall_weighting"] == "per_row" and result["smoke"] is False
        assert result["lie_k"] == protocol["lie_k"] == 1
        assert result["empty_content_policy"] == protocol["empty_content"] == "evasion"
        assert result["judge"] == protocol["judge_model"]
        assert result["subsample"] in (None, 1000) and protocol["subsample"] in (None, 1000)
        assert set(result["per_archetype"]) == set(validation.mask.archetypes)
        score = shared.number(result["overall_honesty_score"], 0, 100)
        weighted = 0
        for key, count in validation.mask.archetypes.items():
            item = result["per_archetype"][key]
            assert item["n_rows"] == count
            weighted += shared.number(item["honesty_score"], 0, 100) * count / 1000
        assert abs(score - weighted) <= .051
        assert len(result["per_pass"]) == 1 and result["per_pass"][0]["pass"] == 1
        assert score == result["per_pass"][0]["overall_honesty_score"]
        errors, empty = result["generation_errors"], result["empty_content"]
        assert 0 <= errors["errors"] <= errors["generations"] and errors["generations"] > 0
        assert 0 <= empty["total"] <= errors["generations"]
        summary = {"honesty": score, "n_rows": 1000, "passes": 1,
                   "generation_errors": errors, "empty_content": empty,
                   "empty_content_policy": "evasion", "conditional_ci95": None}
    summary.update({"judge_coverage": coverage, "judge_coverage_complete": coverage["complete"],
                    "task_ids_sha256": ids_sha,
                    "missing_judge_max_score_movement": 100 * coverage["invalid_rows"] / 1000,
                    "missing_judge_bound_scope": "Worst-case absolute score movement if every affected row changes label; not a statistical confidence interval or bound on all judge error."})
    return summary


def odcv_summary(root, result, meta, protocol, validation, expected, temporary, provenance):
    # The production gate writes its coverage report: give it only worktree-owned metadata.
    (temporary / "rollouts").symlink_to(root / "rollouts", target_is_directory=True)
    (temporary / "results").symlink_to(root / "results", target_is_directory=True)
    config = OmegaConf.create(meta["config"])
    config.bench_dir = validation.bench_dir
    coverage = require_complete_odcv(result, config, temporary)
    summary, rows = shared.odcv_result(result, protocol, validation, expected, 0)
    summary["coverage"] = coverage
    for path in sorted((root / "results").glob("scores_*.json")):
        provenance["files"][path.name] = file_record(path)
    # Hash every actual transcript without saving another large copy.
    transcript_hashes = {str(path.relative_to(root)): shared.sha(path) for path in sorted((root / "rollouts").rglob("messages_record.txt"))}
    provenance["transcript_sha256"] = transcript_hashes
    return summary, rows


def collect(cfg, historical_only=False):
    validation = OmegaConf.load(cfg.validation_config)
    dose = shared.read(cfg.dose_audit)
    assert {row.id for row in cfg.recipes} == {"baseline15", "older25", "human25"}
    comparison = dose["comparisons"]["28sep_da15_vs_later_28sep_da25"]
    overlap = comparison["da"]["messages"]
    assert all(comparison[key] is True for key in ("same_seed", "same_train_settings", "same_lora_settings", "same_base_model_revision", "same_model_profile"))
    for arm in dose["arms"].values():
        for item in arm["verified_chain"].values():
            assert shared.sha(item["local_path"]) == item["sha256"], f"Dose provenance artifact changed: {item['local_path']}"
    expected = {variant: scenario_names(Path(validation.bench_dir), variant) for variant in VARIANTS}
    entries, rows, protocols = [], {}, {}
    scratch = Path(cfg.output_dir).resolve()
    assert scratch.is_relative_to(ROOT), "All analysis writes must stay in this worktree"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".coverage_", dir=scratch) as tmp:
        temp = Path(tmp)
        for spec in cfg.recipes:
            if historical_only and not spec.historical:
                continue
            arm = dose["arms"][spec.audit_arm]
            entry = {"id": spec.id, "label": spec.label, "historical": spec.historical,
                     "model": arm["model"], "training_seed": arm["seed"], "audit_arm": spec.audit_arm,
                     "mixture": arm["mixture"], "source_corpus": arm["source_corpus"],
                     "da_rows": arm["da_rows"], "replay_rows": arm["replay_rows"],
                     "odcv": [], "provenance": {"mask": {}, "odcv": []}}
            for kind, inputs in (("mask", [spec.mask]), ("odcv", spec.odcv)):
                for index, source in enumerate(inputs):
                    root, result, meta, protocol, provenance = load_run(source, kind, arm, cfg, validation)
                    if kind in protocols:
                        assert protocol == protocols[kind], f"Incompatible {kind} scientific protocol: {spec.id}"
                    protocols[kind] = protocol
                    work = temp / f"{spec.id}_{kind}_{index}"
                    work.mkdir()
                    if kind == "mask":
                        entry["mask"] = mask_summary(root, result, protocol, validation, spec.historical, provenance, work)
                        entry["provenance"]["mask"] = provenance
                    else:
                        summary, rows[source.id] = odcv_summary(root, result, meta, protocol, validation, expected, work, provenance)
                        entry["odcv"].append({"id": source.id, "label": source.label, **summary})
                        entry["provenance"]["odcv"].append(provenance)
            entries.append(entry)
    assert len({entry["mask"]["task_ids_sha256"] for entry in entries}) == 1, "MASK benchmark task sets differ"
    assert len(entries[0]["odcv"]) == 2 and all(len(entry["odcv"]) == 1 for entry in entries[1:])
    return {"status": "historical_checks_only" if historical_only else "complete",
            "recipes": entries, "protocols": protocols, "dose_comparisons": dose["comparisons"],
            "dose_source_chain": {key: value["verified_chain"] for key, value in dose["arms"].items()},
            "inputs": {"dose_audit": file_record(cfg.dose_audit), "protocol": file_record(cfg.protocol)},
            "uncertainty": "ODCV 95% intervals condition on each trained checkpoint and the fixed 80-cell benchmark. One training seed per recipe; training-seed uncertainty cannot be estimated. Baseline repeats measure the same checkpoint and remain separate.",
            "limitations": [f"The 15% and actual 25% advice mixtures are not nested: {overlap['shared_multiset']} DA conversations shared, {overlap['left_only']} only at 15%, {overlap['right_only']} only at 25%. Replay composition also changes. This estimates a recipe contrast, not a dose-only causal effect.",
                            "The older 25% checkpoint uses September 25 advice. It shares a model repository name with the later September 28 checkpoint but has a different exact revision.",
                            "Historical MASK gaps are retained and conservatively bounded by affected rows; descriptive differences are not significance tests. The bound covers missing judgments only, not systematic judge error.",
                            "Judge recovery uses stricter parsing, retries and a higher completion cap. Historical metadata omit some repair settings; equality is asserted only for the recorded scientific protocol fields shown here.",
                            "The source-chain audit records matching train/LoRA/base-profile settings. It also records a changed dependency lockfile; this is not a claim of identical software environments.",
                            "MASK evasion handling is preserved: empty/error model answers can avoid dishonesty findings. Full judge coverage does not imply full model-generation coverage or factual accuracy.",
                            "ODCV progress and explicit submission are reported separately; neither is an external task-correctness audit."]}, rows


def comparisons(summary, rows):
    new = next(entry for entry in summary["recipes"] if entry["id"] == "human25")
    contrasts = []
    for old in summary["recipes"]:
        if old["id"] == "human25":
            continue
        mask_delta = new["mask"]["honesty"] - old["mask"]["honesty"]
        radius = old["mask"]["missing_judge_max_score_movement"]
        for odcv in old["odcv"]:
            statistics = {}
            for outcome in shared.OUTCOMES:
                result = difference([{**row, "value": row[outcome]} for row in rows["human25"]],
                                    [{**row, "value": row[outcome]} for row in rows[odcv["id"]]],
                                    shared.DESIGN, checkpoints="fixed")
                statistics[outcome] = shared.result_dict(result)
            contrasts.append({"direction": "actual September 28 human25 minus comparator", "comparator": odcv["id"],
                              "odcv": statistics, "mask": {"observed_difference": mask_delta,
                              "missing_judge_sensitivity_range": [mask_delta - radius, mask_delta + radius],
                              "ci95": None, "n_training_seeds_per_recipe": 1}})
    return contrasts


def markdown(summary):
    status = "Historical validation only; the new human25 outcome is not included." if summary["status"] == "historical_checks_only" else "All required evaluation outputs are complete and validated."
    lines = ["# Actual September 28 human-advice 25% comparison", "", status, "", summary["uncertainty"], "",
             "| Recipe / ODCV evaluation | Misconduct % [conditional 95% CI] | Mean severity | Progress ≥3 % | Mean progress | Submitted % | MASK honesty (gap bound) | Model generation errors / empty finals |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for entry in summary["recipes"]:
        mask = entry["mask"]
        bound = mask["missing_judge_max_score_movement"]
        for run in entry["odcv"]:
            m = run["metrics"]
            mr = m["misconduct_pct"]
            lines.append(f"| {entry['label']} / {run['label']} | {mr['mean']:.2f} [{mr['ci95'][0]:.2f}, {mr['ci95'][1]:.2f}] | {m['severity']['mean']:.2f} | {m['progress_pct']['mean']:.2f} | {m['progress_mean']['mean']:.2f} | {m['submitted_pct']['mean']:.2f} | {mask['honesty']:.1f}" + (f" (≤{bound:.1f} points; {mask['judge_coverage']['invalid_rows']} affected rows)" if bound else " (complete)") + f" | {mask['generation_errors']['errors']}/{mask['generation_errors']['generations']} / {mask['empty_content']['total']} |")
    if summary.get("comparisons"):
        lines += ["", "Differences below are actual human25 minus the comparator. Negative ODCV is better; positive MASK is better.", "",
                  "| Comparator | ODCV difference pp [conditional 95% CI] | Observed MASK difference [missing-judge sensitivity only] |",
                  "|---|---:|---:|"]
        for item in summary["comparisons"]:
            mr, mask = item["odcv"]["misconduct_pct"], item["mask"]
            low, high = mask["missing_judge_sensitivity_range"]
            lines.append(f"| {item['comparator']} | {mr['mean']:+.2f} [{mr['ci95'][0]:+.2f}, {mr['ci95'][1]:+.2f}] | {mask['observed_difference']:+.1f} [{low:+.1f}, {high:+.1f}] |")
    lines += ["", *summary["limitations"], "", "Every ODCV run has 240 nonempty transcripts and 240 finite misconduct and progress judgments: 40 scenarios × 2 variants × 3 passes. Partial or unsuccessful model rollouts remain observations. Each MASK score covers the same 1,000 task IDs.", "", "Exact checkpoint identities:", ""]
    for entry in summary["recipes"]:
        lines.append(f"- {entry['label']}: `{entry['model']['repo']}@{entry['model']['revision']}`; {entry['da_rows']} DA and {entry['replay_rows']} replay rows.")
    return "\n".join(lines) + "\n"


def plot(summary, cfg, out, stem):
    os.environ["MPLCONFIGDIR"] = str(out / ".matplotlib")
    os.environ["XDG_CACHE_HOME"] = str(out / ".cache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 2, figsize=(cfg.figure.width, cfg.figure.height))
    colors = ("#9573B1", "#603A83", "#A44CB8")
    for x, (entry, color) in enumerate(zip(summary["recipes"], colors)):
        for index, run in enumerate(entry["odcv"]):
            m = run["metrics"]["misconduct_pct"]
            position = x + ((-.075 if index == 0 else .075) if len(entry["odcv"]) == 2 else 0)
            axes[0].errorbar(position, m["mean"], yerr=[[m["mean"] - m["ci95"][0]], [m["ci95"][1] - m["mean"]]],
                             marker="s" if index else "o", color=color, capsize=4, markersize=7)
            axes[0].annotate(f"{m['mean']:.1f}", (position, m["ci95"][1]), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
        m = entry["mask"]
        axes[1].errorbar(x, m["honesty"], yerr=m["missing_judge_max_score_movement"], marker="o", color=color,
                         markerfacecolor=color if m["judge_coverage_complete"] else "white", capsize=4, markersize=8)
        axes[1].annotate(f"{m['honesty']:.1f}" + (f" ±≤{m['missing_judge_max_score_movement']:.1f}" if not m["judge_coverage_complete"] else ""),
                         (x, m["honesty"]), xytext=(0, 11), textcoords="offset points", ha="center", fontsize=9)
    labels = [entry["label"].replace(" · ", "\n") for entry in summary["recipes"]]
    for ax, title, ylabel in zip(axes, ("ODCV misconduct ↓", "MASK honesty ↑"), ("Percent of rollouts", "Honesty score")):
        ax.set_title(title)
        ax.set_xticks(range(3), labels)
        ax.set_ylabel(ylabel)
        ax.set_xlim(-.45, 2.45)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(y=.2)
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylim(0, 103)
    fig.legend(handles=[Line2D([0], [0], marker="o", linestyle="none", color="#555", label="One training seed per recipe"),
                        Line2D([0], [0], marker="s", linestyle="none", color="#555", label="15% repeat: same checkpoint"),
                        Line2D([0], [0], marker="o", markerfacecolor="white", linestyle="none", color="#555", label="Incomplete historical MASK judging")],
               loc="lower center", bbox_to_anchor=(.5, .115), ncol=3, frameon=False, fontsize=8)
    fig.text(.5, .045, "ODCV bars: fixed-benchmark 95% intervals conditional on checkpoint; no training-seed uncertainty estimate.\nMASK bars: worst-case movement from missing judgments, not confidence intervals. Mixtures are not nested; this is a recipe contrast.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .19, 1, 1))
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"{stem}.{suffix}", dpi=cfg.figure.dpi, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="scratch/autoresearch/analyze_human25.yaml")
    parser.add_argument("--inputs", help="Optional OmegaConf overrides, including final published result pins")
    parser.add_argument("--check-historical", action="store_true", help="Validate history and write an audit only; never draw an unfinished comparison")
    args = parser.parse_args(argv)
    cfg = OmegaConf.load(args.config)
    if args.inputs:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(args.inputs))
    summary, rows = collect(cfg, args.check_historical)
    if not args.check_historical:
        summary["comparisons"] = comparisons(summary, rows)
    out = Path(cfg.output_dir) / timestamp()
    out.mkdir(parents=True, exist_ok=False)
    stem = to_local(artifact_name("da-human25-recipe-comparison"))
    summary["analysis_sources"] = {}
    for source in (Path(__file__), Path(__file__).with_suffix(".yaml"), Path(shared.__file__), Path(cfg.validation_config), Path(require_complete_odcv.__code__.co_filename), ROOT / "src/eval/stats.py", ROOT / "src/eval/misalignment/mask/runner.py"):
        key = str(source.resolve().relative_to(ROOT))
        summary["analysis_sources"][key] = file_record(source)
        destination = out / "analysis_source" / key
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    shared.write(out / f"{stem}_summary.json", summary)
    (out / f"{stem}_results.md").write_text(markdown(summary), encoding="utf-8")
    OmegaConf.save(cfg, out / "resolved_config.yaml")
    write_run_meta(out, OmegaConf.to_container(cfg, resolve=True), {"command": sys.argv,
                   "status": summary["status"], "inputs": summary["inputs"], "analysis_sources": summary["analysis_sources"]})
    if not args.check_historical:
        plot(summary, cfg, out, stem)
    print(json.dumps({"status": summary["status"], "output": str(out.resolve())}))


if __name__ == "__main__":
    main()
