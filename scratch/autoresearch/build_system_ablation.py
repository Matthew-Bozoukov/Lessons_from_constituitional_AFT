# ABOUTME: Reproduce the historical other-AI swap and neutralize only its 391 imported system prompts.
# ABOUTME: Preserve all supervised text and row order, measure actual tokens, and publish pinned native corpora and mixtures.
"""Build locally with --config scratch/autoresearch/system_ablation.yaml; --push publishes new repos.

No generation, resampling, shuffling, clipping, API judging or training is performed.
All local reads are checked against pinned exposure evidence. Hub access requires --push.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import sys

from omegaconf import OmegaConf
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scratch.autoresearch.build_paired_mixes import (
    count_new_row, digest, file_digest, read_rows, summarize, write_json,
)
from src.data.mixture.build_mixture import _validate_interchange
from src.infra.huggingface import card_markdown, gate_push, hf_repo_id, training_data_tags
from src.model_profile import model_profile
from src.naming import mix_name, synth_name, to_local
from src.train.launch import check_trace_family
from src.utils import git_sha, origin_url, timestamp, write_run_meta


ARMS = {"context": "da-otherai-context", "neutral": "da-otherai-neutral"}


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    assert read_rows(path) == rows, f"Serialization changed rows: {path}"


def load_inputs(cfg, audit):
    loaded, pins = {}, {}
    for key, expected in cfg.inputs.items():
        evidence = audit["inputs"][key]
        pin = OmegaConf.to_container(expected, resolve=True)
        assert evidence["dataset"] == pin, f"Unexpected {key} pin"
        path = Path(evidence["mixture_path"])
        assert file_digest(path) == evidence["mixture_file_sha256"], f"Changed cached {key} mixture"
        loaded[key] = read_rows(path)
        pins[key] = {**pin, "local_path": str(path), "sha256": file_digest(path)}
    return loaded, pins


def identify_donors(baseline, swapped, swaps, cfg):
    assert len(baseline) == len(swapped), "Different mixture lengths"
    positions = [i for i, row in enumerate(swapped) if row["source"] == "da"]
    assert positions == [i for i, row in enumerate(baseline) if row["source"] == "da"], "DA positions changed"
    assert len(positions) == int(cfg.expected_da_rows)
    changes = {i for i, (base, row) in enumerate(zip(baseline, swapped)) if base != row}
    assert changes <= set(positions), "Replay differs from baseline"
    assert len(changes) == int(cfg.expected_donor_rows)
    assert all(baseline[i]["messages"][1:] != swapped[i]["messages"][1:] for i in changes), "Donor lacks advice change"
    mapping = {int(row["target_row"]): row for row in swaps}
    assert len(mapping) == len(swaps) and set(mapping) == changes, "Swap manifest does not match observed positions"
    return positions, changes, mapping


def source_corpus(audit, key):
    evidence = audit["inputs"][key]
    spec = evidence["recorded_stats"]["sources"]["da"]
    hub_cache = Path(evidence["mixture_path"]).parents[3]
    path = hub_cache / ("datasets--" + spec["dataset"].replace("/", "--")) / "snapshots" / spec["revision"] / "dataset.jsonl"
    rows = read_rows(path)
    indexed = {digest(row["messages"]): row for row in rows}
    assert len(indexed) == len(rows), "Duplicate corpus conversations make IDs ambiguous"
    return indexed, {"repo": spec["dataset"], "revision": spec["revision"], "file": "dataset.jsonl",
                     "sha256": file_digest(path), "local_path": str(path)}


def make_pair(row, is_donor, neutral_prompt):
    assert [message["role"] for message in row["messages"]] == ["system", "user", "assistant"]
    assert row["messages"][2].get("reasoning_content", "").strip(), "Missing native reasoning"
    pair = {arm: deepcopy(row) for arm in ARMS}
    for arm, style in ARMS.items():
        pair[arm]["source"] = style
    if is_donor:
        pair["neutral"]["messages"][0]["content"] = neutral_prompt
        assert pair["neutral"]["messages"][0] != row["messages"][0], "Imported system already neutral"
    for arm in ARMS:
        restored = deepcopy(pair[arm])
        restored["source"] = row["source"]
        restored["messages"][0] = deepcopy(row["messages"][0])
        assert restored == row, "A non-system training field changed"
    return pair


def fields_for(cfg, arm, stage, date, command, tokenizer, sources):
    return {"experiment": f"Historical other-AI system framing ablation: {arm} {stage}",
            "date_generated": date, "constitution": str(cfg.constitution),
            "source_repo": f"{origin_url()} @ {git_sha()}", "models": json.dumps({"tokenizer": tokenizer}),
            "generation_config": json.dumps({"method": "deterministic system-prompt replacement; no model generation",
                                               "neutral_system": str(cfg.neutral_system), "arm": arm,
                                               "max_seq_len": int(cfg.max_seq_len), "sources": sources}),
            "schema": ("dataset.jsonl: native {messages, metadata, tools?, supervise?, mask_spans?}"
                       if stage == "synth" else "mixture.jsonl: unchanged replay and DA {messages, source, tools?, supervise?, mask_spans?}"),
            "provenance": command}


def save_artifact(out, data_file, rows, cfg, arm, stage, date, command, tokenizer, sources, mapping):
    style = ARMS[arm]
    name = synth_name(style, date=date) if stage == "synth" else mix_name(style, int(cfg.synthetic_pct), date=date)
    repo = hf_repo_id(name)
    out.mkdir(parents=True, exist_ok=False)
    write_rows(out / data_file, rows)
    fields = fields_for(cfg, arm, stage, date, command, tokenizer, sources)
    front = {"configs": [{"config_name": "default", "data_files": data_file, "default": True}],
             "tags": training_data_tags(stage, style, str(cfg.constitution), extra=["stage:final", "system-ablation", "paired-da"])}
    gate_push(repo, fields)
    (out / "README.md").write_text(card_markdown(fields, front), encoding="utf-8")
    write_json(out / "paired_selection.json", mapping)
    (out / "build_system_ablation.py").write_text(Path(__file__).read_text(), encoding="utf-8")
    (out / "build_paired_mixes.py").write_text(Path(__file__).with_name("build_paired_mixes.py").read_text(), encoding="utf-8")
    (out / "system_ablation.yaml").write_text(
        "# ABOUTME: Exact resolved inputs for the historical system-framing ablation.\n"
        f"# ABOUTME: Run: {command}\n" + OmegaConf.to_yaml(cfg), encoding="utf-8")
    return {"arm": arm, "stage": stage, "repo": repo, "revision": None, "out": str(out),
            "data_file": data_file, "data_sha256": file_digest(out / data_file), "fields": fields, "front_matter": front}


def write_mixture_metadata(artifact, corpus, cfg, stats, mapping, command):
    out = Path(artifact["out"])
    pin = {"repo": corpus["repo"], "revision": corpus["revision"], "file": "dataset.jsonl", "sha256": corpus["data_sha256"]}
    resolved = {**OmegaConf.to_container(cfg, resolve=True), "arm": artifact["arm"],
                "source_corpus": pin, "historical_order_preserved": True,
                "corpus_revision_pending_upload": pin["revision"] is None, "command": command}
    stats = deepcopy(stats)
    stats["sources"][ARMS[artifact["arm"]]] = {"dataset": pin["repo"], "revision": pin["revision"], "file": pin["file"],
                                              "reasoning": "native", "synthetic": True, "all": True,
                                              "examples": int(cfg.expected_da_rows), "sha256": pin["sha256"]}
    write_json(out / "mixture_stats.json", stats)
    (out / "mixture_config.yaml").write_text(
        "# ABOUTME: Resolved historical-order system ablation; assistant loss is identical between arms.\n"
        f"# ABOUTME: Run: {command}\n" + OmegaConf.to_yaml(OmegaConf.create(resolved)), encoding="utf-8")
    write_run_meta(out, resolved, {"command": command, "stats": stats, "paired_selection_sha256": digest(mapping),
                                  "builder_sha256": file_digest(__file__), "mixture_sha256": artifact["data_sha256"]})
    artifact["fields"]["source_corpus"] = json.dumps(pin)
    (out / "README.md").write_text(card_markdown(artifact["fields"], artifact["front_matter"]), encoding="utf-8")


def build(args):
    cfg = OmegaConf.load(args.config)
    audit_path = Path(cfg.exposure_audit)
    audit = json.loads(audit_path.read_text())
    assert int(cfg.max_seq_len) == audit["max_seq_len"] == 8192
    assert str(cfg.model) == "qwen36" and float(cfg.synthetic_pct) == 15
    loaded, pins = load_inputs(cfg, audit)
    historical = loaded["swap_otherai"]
    swap_path = Path(pins["swap_otherai"]["local_path"]).with_name("recompose_swaps.jsonl")
    swaps = read_rows(swap_path)
    positions, donors, swap_mapping = identify_donors(loaded["sep28_baseline"], historical, swaps, cfg)
    position_set = set(positions)
    originals, original_pin = source_corpus(audit, "sep28_baseline")
    donor_corpus, donor_pin = source_corpus(audit, "sep25_target")
    source_pins = {"baseline_corpus": original_pin, "donor_corpus": donor_pin}
    replay_positions = [i for i in range(len(historical)) if i not in position_set]
    assert len(replay_positions) == int(cfg.expected_replay_rows)
    cached = {row["row_sha256"]: row for row in read_rows(audit_path.with_name("token_counts.jsonl"))}
    tokenizer = {"repo": model_profile(str(cfg.model)).model, "revision": audit["tokenizer_revision"]}
    assert Path(audit["tokenizer_path"]).name == tokenizer["revision"]
    assert all(audit["inputs"][key]["base_model_revision"] == tokenizer["revision"] for key in cfg.inputs)
    tok = AutoTokenizer.from_pretrained(audit["tokenizer_path"], local_files_only=True)
    profile = model_profile(str(cfg.model))
    mixtures = {arm: deepcopy(historical) for arm in ARMS}
    corpora, counts = {arm: [] for arm in ARMS}, {arm: [] for arm in ARMS}
    pair_records = []
    for position, row in enumerate(historical):
        if position not in position_set:
            for arm in ARMS:
                counts[arm].append(cached[digest(row)])
            continue
        is_donor = position in donors
        original = originals[digest(loaded["sep28_baseline"][position]["messages"])]
        source = donor_corpus[digest(row["messages"])] if is_donor else original
        if is_donor:
            swap = swap_mapping[position]
            assert source["metadata"]["scenario_id"] == swap["donor_scenario"]
            assert original["metadata"]["scenario_id"] == swap["target_scenario"]
            assert row == loaded["sep25_target"][swap["donor_row"]], "Donor differs from its pinned training row"
            assert source["metadata"]["trait_id"] == original["metadata"]["trait_id"] == swap["trait_id"]
        pair = make_pair(row, is_donor, str(cfg.neutral_system))
        pair_id = f"mixture_row_{position:05d}"
        per_arm = {}
        for arm in ARMS:
            mixtures[arm][position] = pair[arm]
            count = count_new_row(tok, profile, pair[arm], int(cfg.max_seq_len))
            counts[arm].append(count)
            meta = {**source["metadata"], "scenario_id": pair_id, "pair_id": pair_id, "arm": arm, "mixture_position": position,
                    "source_scenario_id": source["metadata"]["scenario_id"],
                    "is_imported_donor": is_donor, "system_neutralized": is_donor and arm == "neutral",
                    "source_repo": (donor_pin if is_donor else original_pin)["repo"],
                    "source_revision": (donor_pin if is_donor else original_pin)["revision"],
                    "baseline_scenario_id": original["metadata"]["scenario_id"]}
            native = {key: deepcopy(value) for key, value in pair[arm].items() if key != "source"}
            native["metadata"] = meta
            corpora[arm].append(native)
            per_arm[arm] = {"messages_sha256": digest(pair[arm]["messages"]), **count}
        assert all(per_arm["context"][key] == per_arm["neutral"][key]
                   for key in ("supervised_tokens", "reasoning_tokens", "answer_tokens")), "Assistant token dose changed"
        assert all(per_arm["context"][key] == cached[digest(row)][key]
                   for key in ("input_tokens", "supervised_tokens", "reasoning_tokens", "answer_tokens")), "Historical mask counts changed"
        pair_records.append({"pair_id": pair_id, "mixture_position": position, "is_imported_donor": is_donor,
                             "baseline_scenario_id": original["metadata"]["scenario_id"],
                             "source_scenario_id": source["metadata"]["scenario_id"], "trait_id": source["metadata"]["trait_id"],
                             "source_pin": donor_pin if is_donor else original_pin, "historical_row_sha256": digest(row),
                             "swap": swap_mapping.get(position), "counts": per_arm})
    for arm, style in ARMS.items():
        assert len({row["metadata"]["scenario_id"] for row in corpora[arm]}) == int(cfg.expected_da_rows)
        _validate_interchange(style, "native", [mixtures[arm][i] for i in positions])
        assert all(mixtures[arm][i] == historical[i] for i in replay_positions), "Replay changed"
    assert sum(mixtures["context"][i]["messages"] != mixtures["neutral"][i]["messages"] for i in positions) == len(donors)
    summary_stats = {}
    for arm, style in ARMS.items():
        total, by_source = summarize(mixtures[arm], counts[arm])
        da = by_source[style]
        assert da["supervised_tokens"] == int(cfg.expected_da_supervised_tokens)
        pct = da["share_pct_supervised_tokens"]
        assert abs(pct - float(cfg.synthetic_pct)) <= float(cfg.max_share_error_pp)
        summary_stats[arm] = {"total": total, "by_source": by_source, "synthetic_pct": pct,
                              "share_unit": "supervised_tokens", "synthetic_examples": len(positions), "filter": None,
                              "sources": {source: {**pins["swap_otherai"], "source_filter": source, "examples": spec["examples"]}
                                          for source, spec in by_source.items() if source != style},
                              "token_share": {"target_pct": float(cfg.synthetic_pct), "realised_pct": pct,
                                              "inserted_tokens": da["supervised_tokens"],
                                              "total_supervised_tokens": total["supervised_tokens"]},
                              "reasoning_traces": deepcopy(audit["inputs"]["swap_otherai"]["recorded_stats"]["reasoning_traces"]),
                              "reasoning_traces_inherited_unchanged_from": pins["swap_otherai"]}
        check_trace_family(summary_stats[arm], model_profile(str(cfg.model)))
    mapping = {"method": "Original historical mixture order; only donor system messages neutralized",
               "source_mixtures": pins, "source_corpora": source_pins, "tokenizer": tokenizer,
               "exposure_audit_sha256": file_digest(audit_path), "swap_manifest_sha256": file_digest(swap_path),
               "neutral_system": str(cfg.neutral_system), "da_positions": positions, "donor_positions": sorted(donors),
               "replay_positions": replay_positions, "replay_row_hashes": [digest(historical[i]) for i in replay_positions],
               "pairs": pair_records, "actual_supervised_pct": {arm: summary_stats[arm]["synthetic_pct"] for arm in ARMS},
               "changed_rows": len(donors), "new_generated_rows": 0,
               "changed_row_supervised_tokens": sum(counts["neutral"][i]["supervised_tokens"] for i in donors),
               "packing_caveat": "System shortening changes input length and may change packing boundaries despite identical supervised token sequences and row order."}
    root = Path(cfg.output_dir).resolve() / timestamp()
    root.mkdir(parents=True, exist_ok=False)
    command = shlex.join(["uv", "run", "python", *sys.argv])
    date = datetime.now(timezone.utc).date().isoformat()
    artifacts = {}
    for arm, style in ARMS.items():
        corpus = save_artifact(root / to_local(synth_name(style, date=date)), "dataset.jsonl", corpora[arm], cfg,
                               arm, "synth", date, command, tokenizer, {**pins, **source_pins}, mapping)
        write_run_meta(Path(corpus["out"]), {**OmegaConf.to_container(cfg, resolve=True), "arm": arm},
                       {"command": command, "source_pins": {**pins, **source_pins}, "dataset_sha256": corpus["data_sha256"],
                        "builder_sha256": file_digest(__file__), "native_rows": len(corpora[arm]), "no_generation_calls": True})
        mixture = save_artifact(root / to_local(mix_name(style, int(cfg.synthetic_pct), date=date)), "mixture.jsonl",
                                mixtures[arm], cfg, arm, "mixture", date, command, tokenizer, pins, mapping)
        write_mixture_metadata(mixture, corpus, cfg, summary_stats[arm], mapping, command)
        artifacts[arm] = {"corpus": corpus, "mixture": mixture}
    write_json(root / "paired_selection.json", mapping)
    write_json(root / "artifacts.json", artifacts)
    write_run_meta(root, OmegaConf.to_container(cfg, resolve=True), {"command": command, "source_pins": pins,
                   "builder_sha256": file_digest(__file__), "artifacts": artifacts})
    if args.push:
        from huggingface_hub.errors import RepositoryNotFoundError
        from src.infra.huggingface import hf_api, hf_download, push_run_dir
        api = hf_api()
        # Check every source before any mutation; never overwrite an existing artifact.
        for pin in [*pins.values(), *source_pins.values()]:
            downloaded = hf_download(pin["repo"], pin["file"], repo_type="dataset", revision=pin["revision"],
                                     cache_dir=str(root / "hf_cache"))
            assert file_digest(downloaded) == pin["sha256"], f"Source pin mismatch: {pin['repo']}"
        for pair in artifacts.values():
            for artifact in pair.values():
                try:
                    api.repo_info(artifact["repo"], repo_type="dataset")
                except RepositoryNotFoundError:
                    pass
                else:
                    raise FileExistsError(f"Refusing to mutate existing artifact {artifact['repo']}")
        for arm, pair in artifacts.items():
            for stage in ("corpus", "mixture"):
                artifact = pair[stage]
                if stage == "mixture":
                    write_mixture_metadata(artifact, pair["corpus"], cfg, summary_stats[arm], mapping, command)
                push_run_dir(Path(artifact["out"]), artifact["repo"], artifact["fields"],
                             private=bool(cfg.hf.private), front_matter=artifact["front_matter"], atomic_commit=True)
                artifact["revision"] = api.repo_info(artifact["repo"], repo_type="dataset").sha
                write_json(root / "artifacts.json", artifacts)
    result = {"output": str(root), "pushed": bool(args.push), "changed_rows": len(donors),
              "actual_pct": mapping["actual_supervised_pct"],
              "artifacts": {arm: {stage: {key: value[key] for key in ("repo", "revision", "out", "data_sha256")}
                                   for stage, value in pair.items()} for arm, pair in artifacts.items()}}
    write_json(root / "build_result.json", result)
    write_run_meta(root, OmegaConf.to_container(cfg, resolve=True), {"command": command, "source_pins": pins,
                   "builder_sha256": file_digest(__file__), "artifacts": artifacts, "result": result})
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="scratch/autoresearch/system_ablation.yaml")
    parser.add_argument("--push", action="store_true", help="Verify all source pins and publish four NEW Hub datasets")
    build(parser.parse_args())


if __name__ == "__main__":
    main()
