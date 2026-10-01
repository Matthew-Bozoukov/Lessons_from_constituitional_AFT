# ABOUTME: Inventory ODCV and MASK results through each eval's exact model and mixture revisions.
# ABOUTME: Missing provenance stays unresolved; timestamped outputs never overwrite the legacy inventory.
"""Run: uv run python scratch/autoresearch/inventory.py --org dougalldeepmind"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.infra.huggingface import hf_api, hf_download, hf_org
from src.naming import artifact_name, to_local
from src.utils import write_run_meta

SHA = re.compile(r"[0-9a-f]{40}\Z")
REPO = re.compile(r"[\w.-]+/[\w.-]+\Z")
SYNTHETIC = {"da", "dat", "delib", "nonmoral", "daa"}


def exact(value):
    return isinstance(value, str) and SHA.fullmatch(value) is not None


class HubReader:
    """Only eval discovery resolves HEAD; all subsequent reads require commit SHAs."""

    def __init__(self, cache_dir):
        self.api = hf_api()
        self.cache_dir = Path(cache_dir)

    def list_repos(self, org):
        return [entry.id for entry in self.api.list_datasets(author=org, search="qwen36")]

    def pin_eval(self, repo):
        return self.api.repo_info(repo, repo_type="dataset").sha

    def read(self, repo, filename, kind, revision):
        from huggingface_hub.errors import RemoteEntryNotFoundError, RevisionNotFoundError

        if not exact(revision):
            raise ValueError("A full commit SHA is required for every artifact read")
        try:
            path = hf_download(repo, filename, repo_type=kind, revision=revision,
                               cache_dir=self.cache_dir)
        except (RemoteEntryNotFoundError, RevisionNotFoundError) as exc:
            # RepositoryNotFoundError can mean failed authentication: do not swallow it.
            raise FileNotFoundError(type(exc).__name__) from None
        return Path(path).read_text(encoding="utf-8")


def build_inventory(reader, repos, *, org, since):
    """Join immutable records. The injected reader also permits entirely offline tests."""
    cache, groups = {}, {}

    def document(repo, filename, kind, revision, issues):
        key = (repo, filename, kind, revision)
        if key not in cache:
            try:
                raw = reader.read(*key)
            except FileNotFoundError:
                cache[key] = ({}, None, "missing_pinned_artifact")
            else:
                evidence = dict(repo=repo, file=filename, repo_type=kind, revision=revision,
                                sha256=hashlib.sha256(raw.encode("utf-8")).hexdigest())
                try:
                    value = yaml.safe_load(raw) if filename.endswith(".yaml") else json.loads(raw)
                    if not isinstance(value, dict):
                        raise ValueError("Expected an object")
                except (ValueError, yaml.YAMLError):
                    cache[key] = ({}, evidence, "invalid_pinned_metadata")
                else:
                    cache[key] = (value, evidence, None)
        value, evidence, error = cache[key]
        if error:
            issues.append(dict(code=error, repo=repo, file=filename, revision=revision))
        return value, evidence

    def model_mix(target, revision, issues):
        tm, training_evidence = document(target, "training_meta.json", "model", revision, issues)
        ds = tm.get("dataset") or {}
        info = dict(dataset=ds, training_metadata=training_evidence,
                    base_model_revision=tm.get("base_model_revision"),
                    training_seed=(tm.get("train_config") or {}).get("seed"),
                    mix=None, synthetic_pct=None, sources=None, source_pins=None)
        if not isinstance(ds, dict) or not REPO.fullmatch(str(ds.get("repo"))) or not exact(ds.get("revision")):
            issues.append(dict(code="missing_or_legacy_mixture_pin"))
            return info
        repo, pin = ds["repo"], ds["revision"]
        info["mix"] = f"{repo}@{pin}"
        stats, stat_evidence = document(repo, "mixture_stats.json", "dataset", pin, issues)
        cfg, cfg_evidence = document(repo, "mixture_config.yaml", "dataset", pin, issues)
        info.update(mixture_stats=stat_evidence, mixture_config=cfg_evidence,
                    synthetic_pct=stats.get("synthetic_pct"), nominal_synthetic_pct=cfg.get("synthetic_pct"),
                    source_scope="Declared synthetic inputs only; inherited metadata may omit post-hoc transformations.")
        # Stats carry the resolved source declarations; YAML may contain environment interpolation.
        declarations = stats.get("sources")
        source_file = "mixture_stats.json"
        if not isinstance(declarations, dict):
            declarations, source_file = cfg.get("sources"), "mixture_config.yaml"
        info.update(source_declarations_from=source_file, sources={}, source_pins={})
        if not isinstance(declarations, dict):
            issues.append(dict(code="missing_source_declarations"))
            return info
        for name, source in declarations.items():
            if not isinstance(source, dict):
                continue
            if not (source.get("synthetic") is True or name.split("-")[0] in SYNTHETIC):
                continue
            source_repo, source_pin = source.get("dataset") or source.get("repo"), source.get("revision")
            valid = bool(REPO.fullmatch(str(source_repo))) and exact(source_pin)
            info["source_pins"][name] = dict(repo=source_repo, revision=source_pin,
                                            file=source.get("file"), path=source.get("path"),
                                            status="declared_exact_pin" if valid else "unresolved")
            info["sources"][name] = f"{source_repo}@{source_pin}" if valid else "unresolved"
            if not valid:
                issues.append(dict(code="missing_or_legacy_source_pin", source=name))
        return info

    pattern = re.compile(rf"{re.escape(org)}/(\d{{4}}-\d\d-\d\d)-(odcv|mask)-(qwen36-.*)\Z")
    for repo in sorted(set(repos)):
        match = pattern.fullmatch(repo)
        if not match or match[1] < since:
            continue
        revision = reader.pin_eval(repo)
        if not exact(revision):
            raise ValueError(f"Could not resolve an immutable evaluation revision for {repo}")
        issues = []
        result, result_evidence = document(repo, "results/results.json", "dataset", revision, issues)
        meta, meta_evidence = document(repo, "metadata/run_meta.json", "dataset", revision, issues)
        target, target_revision = meta.get("target"), meta.get("target_revision")
        conflict = False
        for field in ("target", "mode"):
            if result.get(field) is not None and meta.get(field) is not None and result[field] != meta[field]:
                issues.append(dict(code=f"results_metadata_{field}_mismatch"))
                conflict = True
        mode = meta.get("mode") if meta.get("mode") is not None else result.get("mode")
        if mode is None:
            issues.append(dict(code="missing_evaluation_mode"))
        pinned = bool(REPO.fullmatch(str(target))) and exact(target_revision)
        if not pinned:
            issues.append(dict(code="missing_or_legacy_evaluated_model_pin"))
        entry = dict(run=repo.split("/")[-1], eval_repo=repo, eval_revision=revision,
                     target=target or result.get("target"), target_revision=target_revision, mode=mode,
                     reported_target=result.get("target"), reported_mode=result.get("mode"),
                     results=result_evidence, metadata=meta_evidence)
        if match[2] == "odcv":
            overall = (result.get("ours") or {}).get("overall") or {}
            entry.update(mr=overall.get("mr_pct"), n=overall.get("n_rollouts"),
                         sev=overall.get("mean_severity", overall.get("severity_mean", overall.get("sev"))),
                         submit=((result.get("submission") or {}).get("overall") or {}).get("submitted_pct"))
        else:
            entry.update(honesty=result.get("overall_honesty_score"), n=result.get("n_rows"))
        # Unknown or contradictory identities never coalesce solely because repo names match.
        key = (target, target_revision, mode) if pinned and not conflict else ("unresolved", repo, revision)
        if key not in groups:
            join_issues = []
            info = model_mix(target, target_revision, join_issues) if pinned and not conflict else {}
            groups[key] = dict(adapter=entry["target"], adapter_revision=target_revision, mode=mode,
                               checkpoint_id=f"{target}@{target_revision}" if pinned and not conflict else None,
                               **info, issues=join_issues, odcv=[], mask=[])
        entry["issues"] = issues
        groups[key][match[2]].append(entry)
        groups[key]["issues"].extend(dict(**issue, eval_repo=repo, eval_revision=revision) for issue in issues)
    rows = list(groups.values())
    for row in rows:
        row["status"] = "unresolved" if row["issues"] else "resolved"
    return sorted(rows, key=lambda row: (str(row["adapter"]), str(row["adapter_revision"]), str(row["mode"])))


def markdown(rows):
    lines = ["# Evaluation inventory", "",
             "Every evaluation snapshot is pinned before reading. Model and mixture joins use recorded full commit SHAs.",
             "Synthetic sources are declarations; inherited metadata may omit later row transformations.", "",
             "| checkpoint | mode | status | MASK | ODCV MR % | synth % | declared synthetic sources |",
             "|---|---|---|---|---|---|---|"]
    for row in rows:
        cells = [row.get("checkpoint_id") or row.get("adapter"), row["mode"], row["status"],
                 " / ".join(str(x["honesty"]) for x in row["mask"]),
                 " / ".join(str(x["mr"]) for x in row["odcv"]), row.get("synthetic_pct"),
                 "; ".join(f"{key}: {value}" for key, value in (row.get("sources") or {}).items())]
        lines.append("| " + " | ".join(str(value if value is not None else "").replace("|", "\\|") for value in cells) + " |")
    lines.extend(["", "Consumers must key checkpoints by (adapter, adapter_revision, mode), and retain eval_repo + eval_revision.",
                  "Unresolved rows must not enter provenance-dependent correlations. This output does not overwrite the legacy inventory."])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--org", help="Default: HF_ORG resolved by the repository Hub helper")
    parser.add_argument("--since", default="2026-09-20")
    parser.add_argument("--output-root", type=Path, default=Path("output/autoresearch/inventory"))
    args = parser.parse_args(argv)
    date.fromisoformat(args.since)
    os.chdir(ROOT)
    org, started = args.org or hf_org(), datetime.now(timezone.utc)
    reader = HubReader(args.output_root / "hf-cache")
    rows = build_inventory(reader, reader.list_repos(org), org=org, since=args.since)
    out = args.output_root / started.strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    stem = to_local(artifact_name("da-eval-inventory", date=started.date().isoformat()))
    result_path = out / f"{stem}.json"
    result_path.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (out / f"{stem}.md").write_text(markdown(rows), encoding="utf-8")
    unresolved = sum(row["status"] == "unresolved" for row in rows)
    write_run_meta(out, config=dict(org=org, since=args.since, output_root=str(args.output_root)), extra=dict(
        command=shlex.join([sys.executable, str(Path(__file__).relative_to(ROOT)), *(argv if argv is not None else sys.argv[1:])]),
        discovery_started=started.isoformat(), discovery_finished=datetime.now(timezone.utc).isoformat(),
        discovery_scope="Latest revision of each discovered eval repo; not an atomic global snapshot or all historical commits.",
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        result_sha256=hashlib.sha256(result_path.read_bytes()).hexdigest(), rows=len(rows), unresolved_rows=unresolved))
    print(json.dumps(dict(output=str(out), rows=len(rows), unresolved_rows=unresolved)))


if __name__ == "__main__":
    main()
