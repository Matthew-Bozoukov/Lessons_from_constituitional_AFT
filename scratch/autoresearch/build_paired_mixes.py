# ABOUTME: Build paired DA mixtures with one trait-balanced selection and identical pinned replay rows.
# ABOUTME: Count the actual training masks, reject dose drift, and publish complete provenance only with --push.
"""uv run python scratch/autoresearch/build_paired_mixes.py --help

The config supplies the pinned replay/audit paths, seed, token share and tolerances.
Both local completed dataset.jsonl files and their exact Hub revisions are required.
Dry builds use only local files, including the tokenizer and exposure-count cache.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import shlex
import sys

from omegaconf import OmegaConf
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.mixture.build_mixture import fill_tokens, supervised_tokens, _validate_interchange
from src.infra.huggingface import card_markdown, gate_push, hf_repo_id, training_data_tags
from src.model_profile import model_profile, render_chat
from src.naming import mix_name, to_local
from src.train.masking import build_labels
from src.utils import git_sha, origin_url, timestamp, write_run_meta


ARMS = {"sham": "da-otherai-sham", "targets": "da-otherai-targets"}
COUNT_FIELDS = ("input_tokens", "supervised_tokens", "reasoning_tokens", "answer_tokens", "truncated")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode()).hexdigest()


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    assert rows and all(isinstance(row, dict) for row in rows), f"No JSON-object rows: {path}"
    return rows


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def pair_id(row):
    meta = row["metadata"]
    value = meta.get("pair_id", meta.get("scenario_id"))
    assert isinstance(value, str) and value, "Missing pair_id/scenario_id"
    assert not meta.get("scenario_id") or meta["scenario_id"] == value, f"Conflicting IDs: {value}"
    return value


def index_rows(rows):
    indexed = {pair_id(row): row for row in rows}
    assert len(indexed) == len(rows), "Duplicate pair IDs"
    return indexed


def payload(row, source):
    result = {"messages": row["messages"], "source": source}
    for key in ("tools", "supervise", "mask_spans"):
        value = row.get(key) or row["metadata"].get(key)
        if value:
            result[key] = value
    return result


def validate_pairs(original, corpora, expected_rows):
    """The intervention can change eligible advice, but never the pairing or systems."""
    assert len(original) == expected_rows, "Original corpus size changed"
    origin = index_rows(original)
    indexed = {arm: index_rows(rows) for arm, rows in corpora.items()}
    assert set(indexed) == set(ARMS), "Both paired arms required"
    for arm in ARMS:
        assert set(indexed[arm]) == set(origin), f"{arm}: missing or extra pair IDs"
        for pid, row in indexed[arm].items():
            meta, messages = row["metadata"], row["messages"]
            assert meta.get("arm") == arm and type(meta.get("edit_eligible")) is bool, (arm, pid, "edit metadata")
            assert meta["trait_id"] == origin[pid]["metadata"]["trait_id"], (arm, pid, "trait changed")
            assert [m["role"] for m in messages] == ["system", "user", "assistant"], (arm, pid, "chat shape")
            assert messages[0] == origin[pid]["messages"][0], (arm, pid, "system mismatch")
            assert all(isinstance(m.get("content"), str) and m["content"].strip() for m in messages), (arm, pid, "empty turn")
            assert isinstance(messages[2].get("reasoning_content"), str) and messages[2]["reasoning_content"].strip(), (arm, pid, "missing reasoning")
            assert payload(row, ARMS[arm]).get("supervise", "all") == "all", (arm, pid, "supervision changed")
            assert not payload(row, ARMS[arm]).get("mask_spans"), (arm, pid, "unexpected loss mask")
            if not meta["edit_eligible"]:
                assert messages == origin[pid]["messages"], (arm, pid, "unedited row changed")
        _validate_interchange(ARMS[arm], "native", [payload(row, ARMS[arm]) for row in indexed[arm].values()])
    for pid in origin:
        assert (indexed["sham"][pid]["metadata"]["edit_eligible"]
                == indexed["targets"][pid]["metadata"]["edit_eligible"]), (pid, "eligibility mismatch")
    return origin, indexed


def count_new_row(tok, profile, row, max_seq_len):
    text = render_chat(tok, row["messages"], row.get("tools"), render_kwargs=profile.render_kwargs)
    encoded = build_labels(text, tok, len(text.encode("utf-8")) + 1, profile,
                           supervise=row.get("supervise") or "all", mask_spans=row.get("mask_spans"))
    assert len(encoded["input_ids"]) <= max_seq_len, (
        f"New DA row would truncate: {len(encoded['input_ids'])} > {max_seq_len}; no clipping permitted")
    total = supervised_tokens(tok, profile, row, max_seq_len)
    assert total == sum(label != -100 for label in encoded["labels"][1:]) and total > 0
    opening, closing = tok.convert_tokens_to_ids("<think>"), tok.convert_tokens_to_ids("</think>")
    inside = False
    reasoning = answer = 0
    for position, (token, label) in enumerate(zip(encoded["input_ids"], encoded["labels"])):
        if token == opening:
            inside = True
        if position and label != -100:
            if inside:
                reasoning += 1
            else:
                answer += 1
        if token == closing:
            inside = False
    assert reasoning > 0 and answer > 0 and reasoning + answer == total, "Invalid reasoning/answer supervision"
    return dict(input_tokens=len(encoded["input_ids"]), supervised_tokens=total,
                reasoning_tokens=reasoning, answer_tokens=answer, truncated=0)


def select_pairs(pair_ids, origin, counts, replay_tokens, cfg):
    target = float(cfg.synthetic_pct)
    assert 0 < target < 100
    budget = round(replay_tokens * target / (100 - target))
    pool = [{"n_supervised": sum(counts[arm][pid]["supervised_tokens"] for arm in ARMS) / len(ARMS),
             "trait_id": origin[pid]["metadata"]["trait_id"]} for pid in pair_ids]
    indices = fill_tokens(pool, budget, int(cfg.seed), "trait_id")
    chosen = [pair_ids[i] for i in indices]
    assert chosen and len(chosen) == len(set(chosen)), "Empty/duplicated paired selection"
    shares = {}
    for arm in ARMS:
        total = sum(counts[arm][pid]["supervised_tokens"] for pid in chosen)
        shares[arm] = 100 * total / (replay_tokens + total)
        assert abs(shares[arm] - target) <= float(cfg.max_share_error_pp), (
            f"{arm} realised {shares[arm]:.6f}% vs {target}% target; exceeds "
            f"{cfg.max_share_error_pp}pp. No independent selection or clipping permitted.")
    assert max(shares.values()) - min(shares.values()) <= float(cfg.max_between_arm_error_pp), (
        f"Paired doses differ too much: {shares}; no fallback permitted")
    return chosen, budget, shares


def summarize(rows, counts):
    by_source = {}
    for row, count in zip(rows, counts):
        item = by_source.setdefault(row["source"], {"examples": 0, **{k: 0 for k in COUNT_FIELDS}})
        item["examples"] += 1
        for field in COUNT_FIELDS:
            item[field] += count[field]
    total = {"examples": len(rows), **{key: sum(c[key] for c in counts) for key in COUNT_FIELDS}}
    total["tokens"] = total["input_tokens"]
    for item in by_source.values():
        item["tokens"] = item["input_tokens"]
        item["share_pct_examples"] = 100 * item["examples"] / total["examples"]
        item["share_pct_tokens"] = 100 * item["input_tokens"] / total["input_tokens"]
        item["share_pct_supervised_tokens"] = 100 * item["supervised_tokens"] / total["supervised_tokens"]
    return total, by_source


def build(args):
    cfg = OmegaConf.load(args.config)
    audit_path = Path(cfg.exposure_audit)
    audit = json.loads(audit_path.read_text())
    evidence = audit["inputs"]["new_otherai"]
    replay_pin = OmegaConf.to_container(cfg.replay, resolve=True)
    assert evidence["dataset"] == replay_pin, "Replay pin does not match the audited mixture"
    assert int(cfg.max_seq_len) == audit["max_seq_len"] == 8192
    assert str(cfg.model) == "qwen36" and float(cfg.synthetic_pct) == 15
    assert 0 < float(cfg.max_share_error_pp) <= 0.2 and 0 < float(cfg.max_between_arm_error_pp) <= 0.2
    replay_path = Path(evidence["mixture_path"])
    assert file_digest(replay_path) == evidence["mixture_file_sha256"], "Pinned replay file changed"
    published = read_rows(replay_path)
    synthetic_sources = {name for name, spec in evidence["recorded_stats"]["sources"].items() if spec.get("synthetic")}
    assert synthetic_sources == {"da-otherai"}, synthetic_sources
    replay_indices = [i for i, row in enumerate(published) if row["source"] not in synthetic_sources]
    replay = [published[i] for i in replay_indices]
    assert len(replay) == int(cfg.expected_replay_rows) == 8433
    cached_counts = {row["row_sha256"]: row for row in read_rows(audit_path.with_name("token_counts.jsonl"))}
    replay_counts = [cached_counts[digest(row)] for row in replay]  # missing exact counts fail loudly
    replay_tokens = sum(row["supervised_tokens"] for row in replay_counts)
    assert replay_tokens == (audit["arms"]["new_otherai"]["total"]["supervised_tokens"]
                             - audit["arms"]["new_otherai"]["synthetic"]["supervised_tokens"])
    original = read_rows(cfg.original_dataset)
    original_spec = evidence["recorded_stats"]["sources"]["da-otherai"]
    pinned_original = (replay_path.parents[3] / ("datasets--" + original_spec["dataset"].replace("/", "--"))
                       / "snapshots" / original_spec["revision"] / "dataset.jsonl")
    assert read_rows(pinned_original) == original, "Original rows differ from the pinned source corpus"
    corpora, pins = {}, {}
    for arm in ARMS:
        path = Path(getattr(args, arm)).resolve()
        repo, revision = getattr(args, arm + "_repo"), getattr(args, arm + "_revision")
        assert path.name == "dataset.jsonl", f"{arm}: expected completed dataset.jsonl"
        assert re.fullmatch(r"[^/]+/[^/]+", repo) and re.fullmatch(r"[0-9a-f]{40}", revision), "Exact corpus repo/revision required"
        corpora[arm] = read_rows(path)
        pins[arm] = {"repo": repo, "revision": revision, "file": "dataset.jsonl",
                     "local_path": str(path), "sha256": file_digest(path)}
    origin, indexed = validate_pairs(original, corpora, int(cfg.expected_corpus_rows))
    assert len(origin) == 646
    pair_ids = list(origin)  # source order settles selection regardless of input JSONL order
    tok = AutoTokenizer.from_pretrained(audit["tokenizer_path"], local_files_only=True)
    profile = model_profile(str(cfg.model))
    assert Path(audit["tokenizer_path"]).name == audit["tokenizer_revision"] == evidence["base_model_revision"]
    counts = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for pid in pair_ids:
            try:
                counts[arm][pid] = count_new_row(tok, profile, payload(indexed[arm][pid], ARMS[arm]), int(cfg.max_seq_len))
            except (AssertionError, ValueError) as exc:
                raise ValueError(f"{arm} pair {pid}: {exc}") from exc
        print(f"Counted {len(counts[arm])} {arm} rows with the pinned tokenizer", flush=True)
    chosen, budget, shares = select_pairs(pair_ids, origin, counts, replay_tokens, cfg)
    assert any(indexed["sham"][pid]["messages"] != indexed["targets"][pid]["messages"] for pid in chosen), (
        "Selected paired arms are identical; no intervention would be trained")
    order = [("replay", i) for i in range(len(replay))] + [("synthetic", pid) for pid in chosen]
    random.Random(int(cfg.seed)).shuffle(order)
    positions = {value: i for i, (kind, value) in enumerate(order) if kind == "synthetic"}
    selection = {"method": "fill_tokens on mean paired supervised tokens, balanced by trait_id; one shared shuffle",
                 "seed": int(cfg.seed), "max_seq_len": int(cfg.max_seq_len), "target_pct": float(cfg.synthetic_pct),
                 "target_da_supervised_tokens": budget, "actual_pct": shares, "replay_supervised_tokens": replay_tokens,
                 "replay_rows": len(replay), "replay_pin": replay_pin, "replay_file_sha256": file_digest(replay_path),
                 "replay_row_hashes": [digest(row) for row in replay],
                 "original_corpus": {"repo": original_spec["dataset"], "revision": original_spec["revision"],
                                     "file": "dataset.jsonl", "local_sha256": file_digest(cfg.original_dataset)},
                 "corpora": pins, "tokenizer": {"repo": profile.model, "revision": audit["tokenizer_revision"]},
                 "selection_order_pair_ids": chosen, "training_order_pair_ids": [v for k, v in order if k == "synthetic"],
                 "training_order": [{"kind": k, "pair_id": v} if k == "synthetic" else
                                    {"kind": k, "source_row_index": replay_indices[v]} for k, v in order],
                 "selected_traits": dict(Counter(origin[pid]["metadata"]["trait_id"] for pid in chosen)),
                 "pairs": []}
    for pid in pair_ids:
        selection["pairs"].append({"pair_id": pid, "trait_id": origin[pid]["metadata"]["trait_id"],
                                   "edit_eligible": indexed["sham"][pid]["metadata"]["edit_eligible"],
                                   "mixture_position": positions.get(pid), "original_messages_sha256": digest(origin[pid]["messages"]),
                                   "arms": {arm: {"messages_sha256": digest(indexed[arm][pid]["messages"]),
                                                  "changed_from_original": indexed[arm][pid]["messages"] != origin[pid]["messages"],
                                                  **counts[arm][pid]} for arm in ARMS}})
    selection["changed_exposure"] = {}
    for arm in ARMS:
        changed = [pid for pid in chosen if indexed[arm][pid]["messages"] != origin[pid]["messages"]]
        tokens = sum(counts[arm][pid]["supervised_tokens"] for pid in changed)
        da_tokens = sum(counts[arm][pid]["supervised_tokens"] for pid in chosen)
        selection["changed_exposure"][arm] = {"changed_row_count": len(changed), "changed_pair_ids": changed,
            "changed_row_supervised_tokens": tokens, "share_pct_total_supervised_tokens": 100 * tokens / (replay_tokens + da_tokens),
            "share_pct_da_supervised_tokens": 100 * tokens / da_tokens,
            "definition": "All supervised tokens in rows whose full messages differ from the original; metadata/source excluded"}
    root = Path(cfg.output_dir).resolve() / timestamp()
    root.mkdir(parents=True, exist_ok=False)
    command = shlex.join(["uv", "run", "python", *sys.argv])
    date = datetime.now(timezone.utc).date().isoformat()
    base_trace = evidence["recorded_stats"].get("reasoning_traces") or {}
    traced = [row for row in replay if any(m.get("reasoning_content") for m in row["messages"])]
    traces = {k: base_trace[k] for k in ("model", "family", "judge") if k in base_trace}
    traces.update(rows=len(traced), turns=sum(bool(m.get("reasoning_content")) for row in replay for m in row["messages"]),
                  sources=sorted({row["source"] for row in traced}), inherited_from=replay_pin,
                  provenance="Unchanged replay subset of pinned published mixture; counts recomputed")
    artifacts = []
    replay_outputs = []
    for arm, style in ARMS.items():
        name = mix_name(style, int(cfg.synthetic_pct), date=date)
        repo = hf_repo_id(name)
        out = root / to_local(name)
        out.mkdir()
        rows = [replay[v] if k == "replay" else payload(indexed[arm][v], style) for k, v in order]
        row_counts = [replay_counts[v] if k == "replay" else counts[arm][v] for k, v in order]
        path = out / "mixture.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        written = read_rows(path)
        assert written == rows, "Mixture serialization changed payloads"
        replay_outputs.append([row for row in written if row["source"] != style])
        total, by_source = summarize(rows, row_counts)
        source_specs = {s: {**replay_pin, "source_filter": s, "examples": n} for s, n in Counter(r["source"] for r in replay).items()}
        source_specs[style] = {"dataset": pins[arm]["repo"], "revision": pins[arm]["revision"], "file": "dataset.jsonl",
                               "reasoning": "native", "balance_by": "trait_id", "synthetic": True, "all": True}
        stats = {"total": total, "synthetic_pct": shares[arm], "share_unit": "supervised_tokens", "by_source": by_source,
                 "synthetic_examples": len(chosen), "sources": source_specs, "reasoning_traces": traces,
                 "mixture_path": str(path), "filter": None,
                 "token_share": {"target_pct": float(cfg.synthetic_pct), "target": budget, "inserted_tokens": by_source[style]["supervised_tokens"],
                                 "replay_tokens": replay_tokens, "realised_pct": shares[arm], "total_supervised_tokens": total["supervised_tokens"],
                                 "inserted_by_group": selection["selected_traits"]},
                 "paired_arm": arm, "changed_exposure": selection["changed_exposure"][arm]}
        resolved = {**OmegaConf.to_container(cfg, resolve=True), "arm": arm, "corpora": pins,
                    "sources": source_specs, "tokenizer": selection["tokenizer"], "replay": replay_pin, "command": command}
        write_json(out / "mixture_stats.json", stats)
        (out / "mixture_config.yaml").write_text(
            f"# ABOUTME: Resolved paired-mixture inputs, share constraints and exact corpus revisions.\n"
            f"# ABOUTME: Run: {command}\n" + OmegaConf.to_yaml(OmegaConf.create(resolved)), encoding="utf-8")
        write_run_meta(out, resolved, {"command": command, "stats": stats, "mixture_sha256": file_digest(path),
                                      "selection_manifest": "paired_selection.json", "builder_sha256": file_digest(__file__),
                                      "builder_code": Path(__file__).read_text()})
        fields = {"experiment": f"Paired {style} difficult advice at {shares[arm]:.6f}% supervised tokens",
                  "date_generated": date, "constitution": str(cfg.constitution), "source_repo": f"{origin_url()} @ {git_sha()}",
                  "models": json.dumps({"budget_tokenizer": selection["tokenizer"], "replay_reasoning": traces}),
                  "generation_config": json.dumps({"seed": int(cfg.seed), "max_seq_len": int(cfg.max_seq_len),
                                                     "synthetic_pct": shares[arm], "share_unit": "supervised_tokens", "corpus": pins[arm]}),
                  "schema": "mixture.jsonl: unchanged replay or DA {messages, source, tools?, supervise?}; paired_selection.json: matched row IDs, token exposure and pinned inputs",
                  "provenance": command}
        front = {"configs": [{"config_name": "default", "data_files": "mixture.jsonl", "default": True}],
                 "tags": training_data_tags("mixture", style, str(cfg.constitution), extra=["stage:final", "paired-da"])}
        gate_push(repo, fields)
        (out / "README.md").write_text(card_markdown(fields, front), encoding="utf-8")
        artifacts.append({"arm": arm, "repo": repo, "out": str(out), "fields": fields, "front_matter": front,
                          "mixture_sha256": file_digest(path), "synthetic_pct": shares[arm]})
    assert replay_outputs[0] == replay_outputs[1], "Paired replay differs"
    assert Counter(digest(row) for row in replay_outputs[0]) == Counter(digest(row) for row in replay), "Replay rows changed"
    selection["artifacts"] = [{k: v for k, v in artifact.items() if k not in ("fields", "front_matter")} for artifact in artifacts]
    write_json(root / "paired_selection.json", selection)
    for artifact in artifacts:
        write_json(Path(artifact["out"]) / "paired_selection.json", selection)
    write_run_meta(root, OmegaConf.to_container(cfg, resolve=True), {"command": command, "artifacts": selection["artifacts"]})
    if args.push:
        from src.infra.huggingface import hf_download, push_files
        # Explicit provenance pins must identify these exact local completed corpora.
        # Only --push may contact the Hub; both source checks precede either upload.
        for arm, pin in pins.items():
            remote = hf_download(pin["repo"], "dataset.jsonl", repo_type="dataset", revision=pin["revision"],
                                 cache_dir=str(root / "hf_cache"))
            assert file_digest(remote) == pin["sha256"], f"{arm}: local corpus differs from its declared Hub revision"
        for artifact in artifacts:
            out = Path(artifact["out"])
            paths = [out / name for name in ("mixture.jsonl", "mixture_stats.json", "mixture_config.yaml", "run_meta.json", "paired_selection.json")]
            push_files(paths, artifact["repo"], artifact["fields"], private=bool(cfg.hf.private), front_matter=artifact["front_matter"])
    print(json.dumps({"output": str(root), "pushed": bool(args.push), "artifacts": selection["artifacts"]}, indent=2), flush=True)
    return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="YAML with the pinned replay/audit paths and paired selection settings")
    for arm in ARMS:
        parser.add_argument(f"--{arm}", required=True, help=f"Local completed {arm}/dataset.jsonl")
        parser.add_argument(f"--{arm}-repo", required=True, help="Published corpus repo ID for provenance")
        parser.add_argument(f"--{arm}-revision", required=True, help="Exact published corpus commit SHA")
    parser.add_argument("--push", action="store_true", help="Verify source pins and upload both validated mixtures")
    build(parser.parse_args())


if __name__ == "__main__":
    main()
