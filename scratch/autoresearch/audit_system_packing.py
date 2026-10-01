# ABOUTME: Reconstruct context/neutral pack plans from archived token lengths and the pinned sampler source.
# ABOUTME: Separate recorded facts and recipe-conditional execution from unrecorded runtime RNG or pack traces.
"""Run: uv run python scratch/autoresearch/audit_system_packing.py

Read-only inputs, CPU only, no model loads or network calls. Accelerate source is
separately downloaded from the uv.lock-pinned wheel and verified before use.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.naming import artifact_name, to_local
from src.train.dynamic_batching import route_step
from src.utils import write_run_meta


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def evidence(path):
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def sampler_class(source_dir):
    """Execute only the sampler class from the hash-verified public source, without installing a package."""
    import torch
    from torch.utils.data import RandomSampler

    manifest = json.loads((source_dir / "source_manifest.json").read_text())
    source = source_dir / "data_loader.py"
    assert evidence(source)["sha256"] == manifest["extracted_files"]["accelerate/data_loader.py"]
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    package = next(p for p in lock["package"] if p["name"] == "accelerate")
    assert manifest["version"] == package["version"]
    assert manifest["wheel"] in package["wheels"]
    cls = next(node for node in ast.parse(source.read_text()).body
               if isinstance(node, ast.ClassDef) and node.name == "SeedableRandomSampler")
    scope = dict(torch=torch, RandomSampler=RandomSampler)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(source), "exec"), scope)
    return scope["SeedableRandomSampler"], manifest


def verify_dependency_sources(source_root):
    """Verify the pinned public source evidence and the defaults used by this reconstruction."""
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    evidence_records, paths = {}, []
    for name in ("accelerate", "transformers", "trl"):
        package = next(p for p in lock["package"] if p["name"] == name)
        directory = source_root / (name + "_" + package["version"].replace(".", "_"))
        manifest_path = directory / "source_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        assert manifest["version"] == package["version"] and manifest["wheel"] in package["wheels"]
        paths.append(manifest_path)
        for filename, expected in manifest["extracted_files"].items():
            path = directory / Path(filename).name
            assert evidence(path)["sha256"] == expected
            paths.append(path)
        evidence_records[name] = manifest
    tf = source_root / "transformers_5_14_1"
    local_tf = Path(importlib.util.find_spec("transformers").origin).parent
    for path in tf.glob("*.py"):
        assert path.read_bytes() == (local_tf / path.name).read_bytes()
    trl = source_root / "trl_0_19_1"
    trainer = next(n for n in ast.parse((trl / "sft_trainer.py").read_text()).body
                   if isinstance(n, ast.ClassDef) and n.name == "SFTTrainer")
    assert not {n.name for n in trainer.body if isinstance(n, ast.FunctionDef)} & {"get_train_dataloader", "_get_train_sampler"}
    def field_default(path, cls_name, key):
        cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == cls_name)
        field = next(n for n in cls.body if isinstance(n, ast.AnnAssign) and n.target.id == key)
        return ast.literal_eval(next(k.value for k in field.value.keywords if k.arg == "default"))
    assert field_default(tf / "training_args.py", "TrainingArguments", "train_sampling_strategy") == "random"
    assert field_default(tf / "training_args.py", "TrainingArguments", "data_seed") is None
    assert field_default(tf / "training_args.py", "TrainingArguments", "dataloader_drop_last") is False
    assert field_default(tf / "trainer_pt_utils.py", "AcceleratorConfig", "use_seedable_sampler") is True
    import torch
    import inspect
    import torch.utils.data.sampler as torch_sampler
    torch_dir = source_root / "torch_2_11_0"
    torch_manifest = json.loads((torch_dir / "source_manifest.json").read_text())
    assert torch.__version__ == torch_manifest["version"] == "2.11.0"
    assert torch.version.git_version == torch_manifest["source_commit"]
    assert evidence(torch_dir / "sampler.py")["sha256"] == torch_manifest["sha256"]
    assert (torch_dir / "sampler.py").read_bytes() == Path(inspect.getfile(torch_sampler)).read_bytes()
    evidence_records["torch"] = torch_manifest
    paths.extend([torch_dir / "source_manifest.json", torch_dir / "sampler.py"])
    return evidence_records, paths


def compare_seed(seed, lengths, supervised, donors, sampler, train):
    import torch
    from torch.utils.data import BatchSampler

    n_rows = len(lengths["context"])
    torch.manual_seed(seed)
    generator = sampler(range(n_rows), data_seed=None)
    global_batch = int(train["batch_size"]) * int(train["grad_accum"])
    batches = list(BatchSampler(generator, global_batch, drop_last=False))
    assert sorted(i for batch in batches for i in batch) == list(range(n_rows))
    counts, records = Counter(), []
    forward_passes = Counter()
    changed_packmates, changed_execution, changed_offsets = set(), set(), set()
    for step, batch in enumerate(batches, 1):
        plans = {arm: [[batch[i] for i in part] for part in route_step(
            [lengths[arm][i] for i in batch], int(train["token_budget"]), 1,
            packed=bool(train["packing"]))[0]] for arm in lengths}
        before, after = plans["context"], plans["neutral"]
        assert all(sorted(row for part in plan for row in part) == sorted(batch) for plan in plans.values())
        partition = lambda plan: frozenset(frozenset(part) for part in plan)
        ordered_diff = before != after
        membership_diff = partition(before) != partition(after)
        counts["steps"] += 1
        counts["steps_with_shortened_system"] += bool(set(batch) & donors)
        counts["steps_with_different_ordered_plan"] += ordered_diff
        counts["steps_with_different_pack_membership"] += membership_diff
        counts["steps_with_order_change_only"] += ordered_diff and not membership_diff
        counts["steps_with_different_forward_pass_count"] += len(before) != len(after)
        counts["steps_with_same_plan_but_shorter_inputs"] += before == after and bool(set(batch) & donors)
        membership, execution, offsets = {}, {}, {}
        for arm, plan in plans.items():
            forward_passes[arm] += len(plan)
            membership[arm], execution[arm], offsets[arm] = {}, {}, {}
            for pass_number, part in enumerate(plan):
                offset = 0
                for rank, row in enumerate(part):
                    membership[arm][row] = frozenset(part)
                    execution[arm][row] = (pass_number, rank)
                    offsets[arm][row] = (pass_number, offset)
                    offset += lengths[arm][row]
        changed_packmates.update(i for i in batch if membership["context"][i] != membership["neutral"][i])
        changed_execution.update(i for i in batch if execution["context"][i] != execution["neutral"][i])
        changed_offsets.update(i for i in batch if offsets["context"][i] != offsets["neutral"][i])
        records.append(dict(step=step, rows=batch, supervised_tokens=sum(supervised[i] for i in batch),
                            context=before, neutral=after, ordered_plan_differs=ordered_diff,
                            pack_membership_differs=membership_diff))
    return dict(seed=seed, **counts, forward_passes=dict(forward_passes),
                final_batch_rows=len(batches[-1]), optimizer_row_stream_sha256=digest(batches),
                plans_sha256={arm: digest([record[arm] for record in records]) for arm in lengths},
                rows_with_different_packmates=len(changed_packmates),
                rows_with_different_pass_or_member_index=len(changed_execution),
                rows_with_different_pass_or_packed_offset=len(changed_offsets),
                unchanged_rows_with_different_packmates=len(changed_packmates - donors),
                first_changed_steps=[r["step"] for r in records if r["ordered_plan_differs"]][:10]), records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=ROOT / "output/2026-10-01_autoresearch")
    parser.add_argument("--build", type=Path, default=ROOT / "output/2026-10-01_autoresearch/system_ablation/20261001_040225")
    parser.add_argument("--exposure", type=Path, default=ROOT / "output/exposure_audit/2026-10-01_da_training_exposure")
    args = parser.parse_args(argv)
    source_dir = args.campaign / "packing_audit/source_evidence/accelerate_1_14_0"
    dependency_sources, dependency_paths = verify_dependency_sources(source_dir.parent)
    sampler, sampler_manifest = sampler_class(source_dir)
    pins_path = args.build / "metadata_repair_published.json"
    selection_path = args.build / "paired_selection.json"
    pins = json.loads(pins_path.read_text())
    selection = json.loads(selection_path.read_text())
    cached_path = args.exposure / "token_counts.jsonl"
    cached = {row["row_sha256"]: row for row in read_rows(cached_path)}
    pair_by_position = {pair["mixture_position"]: pair for pair in selection["pairs"]}
    donors = set(selection["donor_positions"])
    mixtures, lengths, supervision, sources, input_paths = {}, {}, {}, {}, [pins_path, selection_path, cached_path]
    for arm in ("context", "neutral"):
        path = Path(pins[arm]["out"]) / pins[arm]["data_file"]
        assert evidence(path)["sha256"] == pins[arm]["data_sha256"]
        mixtures[arm] = read_rows(path)
        metrics = []
        for i, row in enumerate(mixtures[arm]):
            if i in pair_by_position:
                item = pair_by_position[i]["counts"][arm]
                assert item["messages_sha256"] == digest(row["messages"])
            else:
                item = cached[digest(row)]
            assert item["truncated"] == 0
            metrics.append(item)
        lengths[arm] = [item["input_tokens"] for item in metrics]
        supervision[arm] = [item["supervised_tokens"] for item in metrics]
        sources[arm] = dict(repo=pins[arm]["repo"], revision=pins[arm]["revision"],
                            data_sha256=pins[arm]["data_sha256"])
        input_paths.append(path)
    assert supervision["context"] == supervision["neutral"]
    actual_changed = set()
    for i, (before, after) in enumerate(zip(mixtures["context"], mixtures["neutral"], strict=True)):
        scrub = lambda row: {key: ([m for m in value if m["role"] != "system"] if key == "messages" else value)
                             for key, value in row.items() if key != "source"}
        assert scrub(before) == scrub(after), i
        if before["messages"] != after["messages"]:
            actual_changed.add(i)
    assert actual_changed == donors
    assert {i for i, (a, b) in enumerate(zip(lengths["context"], lengths["neutral"], strict=True)) if a != b} == donors
    records = {}
    for path in sorted((args.campaign / "training_records").glob("*/run_meta.json")):
        record = json.loads(path.read_text())
        matches = [arm for arm in pins if record["dataset"]["repo"] == pins[arm]["repo"]]
        if not matches:
            continue
        arm, seed = matches[0], int(record["config"]["seed"])
        assert record["dataset"]["revision"] == pins[arm]["revision"]
        assert record["n_examples"] == len(lengths[arm]) and record["world_size"] == 1
        assert record["base_model_revision"] == selection["tokenizer"]["revision"]
        assert record["config"]["train"]["loss_agg"] == "token_mean"
        records[(arm, seed)] = record
        capture_path = path.with_name("capture_meta.json")
        assert json.loads(capture_path.read_text())["sha256"] == evidence(path)["sha256"]
        input_paths.extend([path, capture_path])
    assert len(records) == 4 and {seed for arm, seed in records} == {0, 1}
    commits = {record["git_sha"] for record in records.values()}
    assert len(commits) == 1
    commit = commits.pop()
    for file in ("src/train/train_lora.py", "src/train/dynamic_batching.py", "src/train/masking.py",
                 "src/model_profile.py", "uv.lock"):
        path = ROOT / file
        assert subprocess.check_output(["git", "show", f"{commit}:{file}"], cwd=ROOT) == path.read_bytes()
        input_paths.append(path)
    now = datetime.now(timezone.utc)
    out = args.campaign / "packing_audit" / now.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    summary = dict(status="conditional_recipe_reconstruction_not_an_executed_pack_trace", training_commit=commit,
                   sources=sources, observed=dict(n_rows=len(lengths["context"]), changed_rows=len(donors),
                   input_tokens={arm: sum(values) for arm, values in lengths.items()},
                   supervised_tokens={arm: sum(values) for arm, values in supervision.items()},
                   truncated_rows=0, world_size=1), seeds=[], runtime_records=[])
    length_rows = [dict(row=i, context=lengths["context"][i], neutral=lengths["neutral"][i],
                        supervised_tokens=supervision["context"][i], donor=i in donors)
                   for i in range(len(lengths["context"]))]
    (out / "paired_token_lengths.jsonl").write_text("".join(json.dumps(row) + "\n" for row in length_rows))
    for seed in sorted({seed for arm, seed in records}):
        cfg = records[("context", seed)]["config"]
        other = records[("neutral", seed)]["config"]
        assert cfg["train"] == other["train"] and cfg["lora"] == other["lora"]
        assert float(cfg["train"]["epochs"]) == 1 and cfg["train"]["packing"]
        result, steps = compare_seed(seed, lengths, supervision["context"], donors, sampler, cfg["train"])
        for arm in lengths:
            runtime = records[(arm, seed)]
            assert runtime["log_history"][-1]["step"] == result["steps"]
            summary["runtime_records"].append(dict(arm=arm, seed=seed, config=runtime["config"]["train"],
                lora_dropout=runtime["config"]["lora"]["dropout"], final_training_record=runtime["log_history"][-1]))
        result["step_record"] = f"seed{seed}_reconstructed_steps.jsonl"
        (out / result["step_record"]).write_text("".join(json.dumps(row) + "\n" for row in steps))
        summary["seeds"].append(result)
    summary["sampler"] = dict(package=sampler_manifest, dependency_sources=dependency_sources, local_torch=importlib.metadata.version("torch"),
        local_transformers=importlib.metadata.version("transformers"),
        algorithm="Accelerate SeedableRandomSampler at epoch=0; data_seed=None uses torch.initial_seed seeded by cfg.seed; CPU PyTorch RandomSampler; BatchSampler(drop_last=False).",
        conditions=["Locked dependency behavior and standard SFTTrainer/Trainer defaults were used without runtime overrides.",
                    "Sampler epoch was zero, default torch device was CPU, and data seed was the configured training seed.",
                    "No resume or unseen runtime state changed the actual permutation. Captured loss history spans steps 5 through 566; no sampler trace or checkpoint RNG was archived.",
                    "Local CPU PyTorch 2.11.0 permutation agrees with the Linux runtime of the same locked version."])
    summary["invariants"] = [
        "Both arms have the same ordered 9,050 conversations after removing system messages and source labels; 391 systems differ.",
        "Per-row supervised-token counts and all non-system conversation fields match; no rows truncate.",
        "The standard random/seedable sampler depends on row count, seed and epoch, not input length. For the same shuffle, optimizer-step membership and row order are identical before packing.",
        "Both arms use one GPU, 16 examples per optimizer step, one epoch, an 8,000-token pack budget, token_mean loss and LoRA dropout=0.05. All four histories end at step 566.",
        "Under the reconstructed shared shuffle, step supervised-token denominators are exactly equal. Each supervised token's explicit loss weight is invariant to the pack partition, including the final 10-row step.",
        "route_step(world_size=1, packed=True) returns plan_packs directly: deterministic first-fit decreasing by input length. No cross-GPU routing applies."]
    summary["limits"] = [
        "Pack counts here are exact for the documented recipe reconstruction, not observed execution telemetry. Runtime did not archive row permutations, actual per-step pack plans, sampler state, RNG state, or dependency attestation.",
        "Same token weights do not imply identical realized gradients: system context changes the forward computation; shorter inputs can change pack membership/order, tensor shapes and random-dropout assignment/consumption, plus floating-point reductions and kernel behavior.",
        "Changed grouping is a component of the implemented intervention and a plausible alternative pathway, not evidence that it caused the measured score shifts. This audit estimates no causal contribution from packing.",
        "LoRA dropout is nonzero. Even an unchanged pack partition can execute shorter tensors; equality of pack membership alone would not isolate semantics.",
        "The collator resets position_ids for each example, so another example's packed offset is not itself a position-id shift. Shortening a system does shift subsequent token positions inside that example; packed offsets can still change stochastic execution.",
        "Packing is designed to isolate example boundaries (reset position_ids, cu_seqlens, seq_idx); this audit does not revalidate the GPU kernels or prove numerical equivalence.",
        "This comparison tests the whole system replacement intervention. It does not separate semantic framing from length, position, packing and stochastic-execution effects or explain their contribution to eval score differences."]
    input_paths.extend([source_dir / "source_manifest.json", source_dir / "data_loader.py", Path(__file__)])
    input_paths.extend(dependency_paths)
    validation_path = source_dir.parent / "2026-10-01_dynamic_batching_validation.json"
    summary["validation"] = json.loads(validation_path.read_text())
    assert summary["validation"]["training_source_sha256"] == evidence(ROOT / "src/train/dynamic_batching.py")["sha256"]
    input_paths.extend([validation_path, ROOT / "tests/test_dynamic_batching.py"])
    summary["input_manifest"] = [evidence(path) for path in input_paths]
    stem = to_local(artifact_name("da-system-packing-audit", date=now.date().isoformat()))
    (out / f"{stem}.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = ["# System replacement: packing audit", "", "These are recipe-conditional pack reconstructions, not captured GPU execution traces.", "",
             "The recorded runs used packing, one GPU, 16 examples per optimizer step, an 8,000-token pack budget, one epoch, token-mean loss, and LoRA dropout 0.05. Each completed 566 steps.", "",
             f"Context/neutral input totals: {summary['observed']['input_tokens']}. Supervised totals: {summary['observed']['supervised_tokens']}. Exactly {len(donors)} of {len(lengths['context'])} systems shorten; no row truncates.", "",
             "Sampler/default source was extracted from SHA256-verified uv.lock-pinned Accelerate 1.14.0, Transformers 5.14.1 and TRL 0.19.1 wheels, without installation. PyTorch 2.11.0 sampler source matches its exact public build commit. Wheel URLs, hashes, and extracted-file hashes are in the JSON and source manifests. Existing dynamic batching tests: 29 passed.", "",
             "| seed | steps | steps with shorter systems | ordered pack plan changes | pack membership changes | order-only changes | passes context → neutral | steps with pass-count change | rows with changed packmates |",
             "|---|---|---|---|---|---|---|---|---|"]
    for result in summary["seeds"]:
        lines.append(f"| {result['seed']} | {result['steps']} | {result['steps_with_shortened_system']} | {result['steps_with_different_ordered_plan']} | {result['steps_with_different_pack_membership']} | {result['steps_with_order_change_only']} | {result['forward_passes']['context']} → {result['forward_passes']['neutral']} | {result['steps_with_different_forward_pass_count']} | {result['rows_with_different_packmates']} |")
    for title, values in (("What is invariant", summary["invariants"]), ("Reconstruction assumptions", summary["sampler"]["conditions"]), ("What this cannot establish", summary["limits"])):
        lines.extend(["", f"## {title}", ""] + [f"- {value}" for value in values])
    lines.extend(["", "Reproduce: `uv run python scratch/autoresearch/audit_system_packing.py`. Inputs and source hashes are in the JSON; per-step plans and paired lengths are alongside it. No training, generation, evaluation, or GPU operations are performed."])
    (out / f"{stem}.md").write_text("\n".join(lines) + "\n")
    write_run_meta(out, vars(args) | {"campaign": str(args.campaign), "build": str(args.build), "exposure": str(args.exposure)},
                   dict(training_commit=commit, input_manifest=summary["input_manifest"], command="uv run python scratch/autoresearch/audit_system_packing.py", reconstruction_status=summary["status"]))
    print(json.dumps(dict(output=str(out), observed=summary["observed"], seeds=summary["seeds"]), indent=2))


if __name__ == "__main__":
    main()
