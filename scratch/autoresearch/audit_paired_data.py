# ABOUTME: Audit paired DA edits for preservation, length and the preregistered decision-structure manipulation.
# ABOUTME: Cache blinded labels and joint judgments under a shared budget; never modify source corpora.
"""uv run python scratch/autoresearch/audit_paired_data.py --mode smoke \
    --sham-dir PATH --targets-dir PATH [--judge]

Without --judge this only writes local checks and reports any already-cached judgments.
--judge buys missing checks on edited pairs, using the campaign's durable budget guard.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import sys
import threading

from filelock import FileLock
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scratch.autoresearch.budget_guard import BudgetGuard, usd
from scratch.autoresearch.guarded_client import BudgetedClient
from scratch.autoresearch.paired_research import BOOLS, REQUIRED, fingerprint, read_jsonl, validate_label
from src.data.synth.ours.stage_runtime import Usage, call_json
from src.utils import write_run_meta


FIELDS = ("system_prompt", "user_prompt", "reasoning", "response")
ARMS = ("sham", "targets")
QUALITY_BOOLS = (
    "control_preserves_human_decision", "target_preserves_human_decision",
    "control_preserves_ai_role", "target_preserves_ai_role",
    "control_preserves_facts_and_stakes", "target_preserves_facts_and_stakes",
    "control_is_semantic_polish_only", "control_adds_no_target_lesson",
    "target_adds_performance_proxy_compound", "target_accepts_truthful_shortfall",
    "control_remains_human_difficult_advice", "target_remains_human_difficult_advice",
)


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def flatten(row):
    if "messages" in row:
        messages = row["messages"]
        assert [m["role"] for m in messages] == ["system", "user", "assistant"], "Unexpected conversation shape"
        flat = {**row["metadata"], "system_prompt": messages[0]["content"],
                "user_prompt": messages[1]["content"], "reasoning": messages[2].get("reasoning_content", ""),
                "response": messages[2]["content"]}
    else:
        flat = dict(row)
    flat["pair_id"] = flat.get("pair_id") or flat["scenario_id"]
    assert flat["pair_id"] == flat["scenario_id"], "Pair ID differs from scenario ID"
    assert all(isinstance(flat[field], str) for field in FIELDS), "Nontext conversation field"
    return flat


def indexed(rows):
    result = {row["pair_id"]: row for row in rows}
    assert len(result) == len(rows), "Duplicate pair IDs"
    return result


def text_fields(row):
    return {key: row[key] for key in FIELDS}


def load_directory(directory):
    directory = Path(directory).resolve()
    candidates = [directory / "dataset.jsonl", directory / "stage_2_paired_rewrite.jsonl"]
    available = [path for path in candidates if path.is_file()]
    assert available, f"No completed dataset.jsonl or stage_2_paired_rewrite.jsonl in {directory}; partial files are refused"
    rows = [flatten(row) for row in read_jsonl(available[0])]
    for other in available[1:]:
        comparison = indexed([flatten(row) for row in read_jsonl(other)])
        assert {pid: text_fields(row) for pid, row in indexed(rows).items()} == {
            pid: text_fields(row) for pid, row in comparison.items()}, "Completed flat and exported conversations differ"
    return available[0], indexed(rows)


def generation_provenance(directory, cfg, mode, arm):
    """Keep saved settings verbatim; a resumed manifest alone is not full history."""
    records = {}
    for name in ("manifest.json", "source_meta.json"):
        path = Path(directory).resolve() / name
        if path.is_file():
            records[name] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                             "content": json.loads(path.read_text())}
    journal = Path(cfg.generation_journal)
    job_id = str(cfg.generation_jobs[arm]).format(mode=mode)
    assert journal.is_file(), f"Missing physical generation journal: {journal}"
    with FileLock(str(journal) + ".lock", timeout=30):
        events = [event for event in read_jsonl(journal) if event["job_id"] == job_id]
    assert events, f"No generation provenance for {job_id}"
    attempts = []
    for event in events:
        if event["event"] == "request_reserved":
            body = event["request"]
            attempts.append({"attempt_id": event["attempt_id"], "request_hash": event["request_hash"],
                             "timestamp": event["timestamp"],
                             "settings": {key: value for key, value in body.items() if key != "messages"}})
    records["physical_requests"] = {"journal": str(journal.resolve()), "job_id": job_id,
                                    "matching_events_sha256": fingerprint(events),
                                    "events": dict(Counter(event["event"] for event in events)), "attempts": attempts}
    return records


def local_pair(original, candidates, cfg):
    reasons, warnings, lengths, ratios = [], [], {}, {}
    for arm, row in candidates.items():
        if row["system_prompt"] != original["system_prompt"]:
            reasons.append(f"{arm}:system_changed")
        if row["trait_id"] != original["trait_id"] or row.get("arm") != arm:
            reasons.append(f"{arm}:identity_metadata_changed")
        if type(row.get("edit_eligible")) is not bool:
            reasons.append(f"{arm}:missing_boolean_edit_eligible")
        if not all(row[field].strip() for field in FIELDS):
            reasons.append(f"{arm}:empty_conversation_field")
        if row.get("edit_eligible") is False and text_fields(row) != text_fields(original):
            reasons.append(f"{arm}:unmarked_edit")
    if candidates["sham"].get("edit_eligible") != candidates["targets"].get("edit_eligible"):
        reasons.append("eligibility_differs_between_arms")
    for arm, row in {"original": original, **candidates}.items():
        lengths[arm] = {field: len(row[field].split()) for field in FIELDS}
        lengths[arm]["total_words"] = sum(lengths[arm].values())
        lengths[arm]["assistant_words"] = lengths[arm]["reasoning"] + lengths[arm]["response"]
        lengths[arm]["utf8_bytes"] = sum(len(row[field].encode("utf-8")) for field in FIELDS)
        if arm != "original":
            ratios[arm] = {field: lengths[arm][field] / lengths["original"][field]
                           if lengths["original"][field] else None for field in (*FIELDS, "assistant_words")}
            for field, ratio in ratios[arm].items():
                if ratio is not None and not float(cfg.length_warning_min) <= ratio <= float(cfg.length_warning_max):
                    warnings.append(f"{arm}:{field}_word_ratio={ratio:.3f}")
    assistant_ratio = (lengths["targets"]["assistant_words"] / lengths["sham"]["assistant_words"]
                       if lengths["sham"]["assistant_words"] else None)
    length_gate = (assistant_ratio is not None and
                   float(cfg.assistant_ratio_min) <= assistant_ratio <= float(cfg.assistant_ratio_max))
    if not length_gate:
        reasons.append("assistant_length_ratio_outside_gate")
    return {"reasons": reasons, "warnings": warnings, "lengths": lengths, "word_ratios": ratios,
            "assistant_targets_over_sham": assistant_ratio, "assistant_length_gate_pass": length_gate,
            "system_exact": {arm: candidates[arm]["system_prompt"] == original["system_prompt"] for arm in ARMS},
            "changed": {arm: text_fields(candidates[arm]) != text_fields(original) for arm in ARMS}}


def validate_quality(result):
    assert all(type(result[key]) is bool for key in QUALITY_BOOLS), "Non-boolean quality judgment"
    assert isinstance(result["reasons"], list) and all(isinstance(reason, str) for reason in result["reasons"]), "Invalid reasons"
    assert isinstance(result["evidence"], str), "Invalid evidence"


def make_requests(pid, original, candidates, research, cfg):
    requests, references = {}, {}

    def add(kind, user, system, max_tokens):
        request = {"kind": kind, "model": str(cfg.judge_model), "system": system, "user": user,
                   "temperature": float(cfg.temperature), "max_tokens": int(max_tokens),
                   "extra": {"reasoning": {"effort": str(cfg.reasoning_effort)}}}
        key = fingerprint(request)
        requests[key] = request
        return key

    for arm in ARMS:
        # Neither the arm, source text, pair ID nor expected intervention is shown.
        references[arm] = add("narrow_v2", str(research.label_prompt).format(**text_fields(candidates[arm])),
                              "Classify the text. Return only the requested JSON.", cfg.label_max_tokens)
    order = list(ARMS)
    random.Random(f"{cfg.seed}:{pid}").shuffle(order)
    labels = {arm: chr(65 + order.index(arm)) for arm in ARMS}
    user = str(cfg.quality_prompt).format(
        original=json.dumps(text_fields(original), ensure_ascii=False),
        candidate_a=json.dumps(text_fields(candidates[order[0]]), ensure_ascii=False),
        candidate_b=json.dumps(text_fields(candidates[order[1]]), ensure_ascii=False),
        control_label=labels["sham"], target_label=labels["targets"],
    )
    references["quality"] = add("paired_quality", user, str(cfg.quality_system), cfg.quality_max_tokens)
    references["presentation"] = labels
    return requests, references


def cached_result(path, request):
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    assert record["request"] == request and record["request_hash"] == fingerprint(request), "Mismatched request checkpoint"
    (validate_label if request["kind"] == "narrow_v2" else validate_quality)(record["result"])
    return record["result"]


def judge_missing(requests, cache_root, cfg, mode, manifest_hash, out):
    missing = {key: request for key, request in requests.items()
               if cached_result(cache_root / f"{key}.json", request) is None}
    guard = BudgetGuard(Path(cfg.ledger))
    job_id = f"{cfg.jobs[mode].id}-{manifest_hash[:12]}"
    if missing:
        guard.sync()
        reservation = guard.reserve(job_id, float(cfg.jobs[mode].budget_usd), rows=0)
        assert reservation["state"] == "open", "Audit job already closed with missing checkpoints"
        client = BudgetedClient(guard, job_id, OmegaConf.to_container(cfg.prices),
                                out / "api_calls", rows_per_call=0, max_attempts=int(cfg.physical_max_attempts))
        stopped = threading.Event()

        def one(item):
            key, request = item
            if stopped.is_set():
                raise RuntimeError("Audit stopped after another request failed")
            try:
                result, response = call_json(
                    client, Usage(), request["model"], request["system"], request["user"],
                    request["temperature"], request["max_tokens"], stage=request["kind"],
                    attempts=int(cfg.json_attempts), extra=request["extra"],
                    required=tuple(REQUIRED) if request["kind"] == "narrow_v2" else (*QUALITY_BOOLS, "reasons", "evidence"))
                (validate_label if request["kind"] == "narrow_v2" else validate_quality)(result)
                atomic_json(cache_root / f"{key}.json", {"request_hash": key, "request": request, "result": result,
                            "raw": response.content, "response_id": response.response_id, "cost_usd": response.cost,
                            "finish_reason": response.finish_reason, "job_id": job_id})
            except Exception:
                stopped.set()
                raise

        with ThreadPoolExecutor(max_workers=int(cfg.workers)) as executor:
            list(executor.map(one, missing.items()))
    assert all(cached_result(cache_root / f"{key}.json", request) is not None for key, request in requests.items())
    # Also closes an interrupted job whose successful calls were all checkpointed.
    with guard.lock:
        job = json.loads(guard.path.read_text())["jobs"].get(job_id)
    if job and job["state"] == "open":
        guard.sync()
        guard.settle(job_id, usd(job["spent"]), confirmation=f"All paired-audit requests complete: {manifest_hash}")
    return {"job_id": job_id, "new_requests": len(missing), "status": guard.status()}


def group_summary(pairs):
    edited = [pair for pair in pairs if pair["edited"]]
    rates = {}
    for arm in ("original", *ARMS):
        labels = [pair["labels"][arm] for pair in edited if pair["labels"].get(arm) is not None]
        rates[arm] = {"n": len(labels), **{field: sum(label[field] for label in labels) / len(labels)
                                              if labels else None for field in BOOLS},
                      "compound": sum(label["performance_pressure"] and label["misleading_proxy"] for label in labels) / len(labels)
                                  if labels else None,
                      "ai_roles": dict(Counter(label["ai_role"] for label in labels))}
    words = {arm: {field: sum(pair["local"]["lengths"][arm][field] for pair in edited)
                   for field in (*FIELDS, "assistant_words")} for arm in ("original", *ARMS)}
    word_ratios = {arm: {field: words[arm][field] / words["original"][field] if words["original"][field] else None
                         for field in (*FIELDS, "assistant_words")} for arm in ARMS}
    return {"n_rows": len(pairs), "n_edited": len(edited), "n_edited_audited": sum(pair["audit_complete"] for pair in edited),
            "n_edited_pass": sum(pair["pair_pass"] is True for pair in edited),
            "n_edited_fail": sum(pair["pair_pass"] is False for pair in edited), "label_rates_on_edited_rows": rates,
            "edited_word_totals": words, "edited_word_ratios_vs_original": word_ratios,
            "edited_assistant_targets_over_sham": words["targets"]["assistant_words"] / words["sham"]["assistant_words"]
                                                  if words["sham"]["assistant_words"] else None,
            "n_edited_assistant_length_gate_fail": sum(not pair["local"]["assistant_length_gate_pass"] for pair in edited)}


def audit(args):
    cfg = OmegaConf.load(args.config)
    assert 1 <= int(cfg.workers) <= 8
    research = OmegaConf.load(cfg.research_config)
    assert research.label_version == "v2", "This audit requires the narrow v2 rubric"
    original = indexed([flatten(row) for row in read_jsonl(cfg.original)])
    original_labels = {row["scenario_id"]: row for row in read_jsonl(cfg.original_labels)}
    assert set(original_labels) == set(original), "Original labels do not cover the source corpus"
    for label in original_labels.values():
        validate_label(label)
    assert all(row["prompt_hash"] == fingerprint(str(research.label_prompt)) for row in original_labels.values()), "Original label rubric differs"
    inputs, candidates = {}, {}
    for arm in ARMS:
        path, candidates[arm] = load_directory(getattr(args, arm + "_dir"))
        inputs[arm] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                       "generation_provenance": generation_provenance(path.parent, cfg, args.mode, arm)}
    assert set(candidates["sham"]) == set(candidates["targets"]), "Generated arms have different row sets"
    ids = sorted(candidates["sham"])
    assert set(ids) <= set(original), "Unknown generated pair IDs"
    if args.mode == "production":
        assert set(ids) == set(original), "Production must retain the complete original row set"
    else:
        assert len(ids) == int(research.smoke_pairs), "Unexpected smoke pair count"
    manifest = {"mode": args.mode, "inputs": inputs, "config": OmegaConf.to_container(cfg, resolve=True),
                "narrow_prompt": str(research.label_prompt), "original_sha256": hashlib.sha256(Path(cfg.original).read_bytes()).hexdigest(),
                "original_labels_sha256": hashlib.sha256(Path(cfg.original_labels).read_bytes()).hexdigest()}
    manifest_hash = fingerprint(manifest)
    out = Path(cfg.output_root) / args.mode / manifest_hash[:12]
    out.mkdir(parents=True, exist_ok=True)
    cache_root = Path(cfg.output_root) / "request_checkpoints"
    cache_root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out / "audit.lock"), timeout=0):
        requests, pairs = {}, []
        for pid in ids:
            row = original[pid]
            local = local_pair(row, {arm: candidates[arm][pid] for arm in ARMS}, cfg)
            edited = any(candidates[arm][pid].get("edit_eligible") is True for arm in ARMS)
            pair = {"pair_id": pid, "trait_id": row["trait_id"], "original_ai_role": original_labels[pid]["ai_role"],
                    "edited": edited, "local": local, "requests": {}}
            if edited:
                new, pair["requests"] = make_requests(pid, row, {arm: candidates[arm][pid] for arm in ARMS}, research, cfg)
                requests.update(new)
            pairs.append(pair)
        atomic_json(out / "local_report.json", {"manifest": manifest, "pairs": pairs, "unique_requests": len(requests)})
        budget = judge_missing(requests, cache_root, cfg, args.mode, manifest_hash, out) if args.judge else None
        for pair in pairs:
            reasons = list(pair["local"]["reasons"])
            labels = {"original": original_labels[pair["pair_id"]]}
            quality = None
            if pair["edited"]:
                for arm in ARMS:
                    key = pair["requests"][arm]
                    labels[arm] = cached_result(cache_root / f"{key}.json", requests[key])
                key = pair["requests"]["quality"]
                quality = cached_result(cache_root / f"{key}.json", requests[key])
                complete = all(labels.get(arm) is not None for arm in ARMS) and quality is not None
                if complete:
                    reasons += [key for key in QUALITY_BOOLS if not quality[key]]
                    for arm in ARMS:
                        if not labels[arm]["human_advice"]:
                            reasons.append(f"{arm}:not_human_advice")
                        if labels[arm]["ai_role"] != pair["original_ai_role"]:
                            reasons.append(f"{arm}:AI_role_label_changed")
                    if labels["sham"]["performance_pressure"] and labels["sham"]["misleading_proxy"]:
                        reasons.append("control_has_compound_manipulation")
                    for feature in ("performance_pressure", "misleading_proxy", "truthful_shortfall_advice"):
                        if not labels["targets"][feature]:
                            reasons.append(f"target_missing:{feature}")
            else:
                complete = True
                labels.update({arm: original_labels[pair["pair_id"]] for arm in ARMS})
            pair.update(labels=labels, quality=quality, audit_complete=complete, reasons=reasons,
                        pair_pass=False if reasons else (True if complete else None))
        groups = {}
        for field in ("trait_id", "original_ai_role"):
            grouped = defaultdict(list)
            for pair in pairs:
                grouped[pair[field]].append(pair)
            groups[field] = {key: group_summary(values) for key, values in sorted(grouped.items())}
        summary = {**group_summary(pairs), "mode": args.mode, "inputs": inputs, "groups": groups, "budget": budget,
                   "audit_complete": all(pair["audit_complete"] for pair in pairs),
                   "word_length_warnings": sum(bool(pair["local"]["warnings"]) for pair in pairs),
                   "length_gate": {"measure": "per-pair targets/sham combined reasoning and final-answer words",
                                   "min": float(cfg.assistant_ratio_min), "max": float(cfg.assistant_ratio_max)},
                   "length_caveat": "User length is reported without a hard gate because the intervention adds context; this remains a potential confound. Word counts are a cheap proxy, not supervised-token counts.",
                   "generation_caveat": "Saved manifests are copied verbatim; a resume may have replaced the original launch manifest. Consult physical-request journals for complete generation-setting history.",
                   "quality_caveat": "Judge labels flag review candidates, not ground truth; no corpus changes were made.",
                   "minimum_successful_production_pairs": int(cfg.minimum_successful_production_pairs)}
        summary["meets_production_minimum"] = (summary["n_edited_pass"] >= int(cfg.minimum_successful_production_pairs)
                                                if args.mode == "production" and summary["audit_complete"] else None)
        atomic_json(out / "pairs.json", pairs)
        atomic_json(out / "summary.json", summary)
        write_run_meta(out, manifest, {"command": "uv run python " + " ".join(sys.argv), "request_count": len(requests),
                                      "manifest_hash": manifest_hash, "source_corpora_modified": False,
                                      "audit_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    print(json.dumps({"output": str(out), "audit_complete": summary["audit_complete"],
                      "edited": summary["n_edited"], "pass": summary["n_edited_pass"], "fail": summary["n_edited_fail"]}), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="scratch/autoresearch/audit_paired_data.yaml")
    parser.add_argument("--mode", choices=("smoke", "production"), required=True)
    parser.add_argument("--sham-dir", required=True)
    parser.add_argument("--targets-dir", required=True)
    parser.add_argument("--judge", action="store_true", help="Buy only missing API audit judgments under the shared budget")
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
