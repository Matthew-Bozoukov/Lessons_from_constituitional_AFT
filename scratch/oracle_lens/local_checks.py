# ABOUTME: CPU-only checks of the oracle-lens setup: tokenizers, the marker (incl. embedding-row evidence via HTTP range
# ABOUTME: reads), prompt rendering, served prompt ids, config match, position counts. Run: PYTHONPATH=. python scratch/oracle_lens/local_checks.py
"""No torch, no GPU, no API spend: Hub downloads of small files and byte ranges only. Writes
output/oracle_lens/local_checks.{json,md}. The release's small files are expected under output/oracle_lens/release
(this script fetches them with allow_patterns if missing).
"""
from __future__ import annotations

import json
import os
import struct
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "scratch" / "steering"))
import common as C  # noqa: E402

OUT = ROOT / "output" / "oracle_lens"
REL_DIR = OUT / "release"
ROLLOUTS = ROOT / "output" / "eval_awareness" / "rebuilt" / "rollouts.jsonl"
VLLM_REF = ROOT / "output" / "steering" / "vllm_reference_da.json"
NEW_REV = "8f33b98937c6031bb49e713dee3e8e185aafd26f"


def env() -> None:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env") or load_dotenv(ROOT.parents[2] / ".env")


def release_small_files() -> Path:
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(C.RELEASE, revision=C.RELEASE_REV, local_dir=REL_DIR,
                                  allow_patterns=["README.md", "PROBE.txt", "code/**", "oracle_lens_model/*.json",
                                                  "oracle_lens_model/*.jinja", "whitening/mean.npy"]))


def embed_rows(repo: str, rev: str, fname: str, key: str, ranges: list[tuple[int, int]]) -> dict[int, np.ndarray]:
    """Rows of a bf16 safetensors tensor by HTTP range request (header first, then only the rows asked for)."""
    import requests
    from huggingface_hub import hf_hub_url

    tok = os.environ.get("HF_TOKEN")
    H = {"Authorization": f"Bearer {tok}"} if tok else {}
    url = hf_hub_url(repo, fname, revision=rev)

    def get(a, b):
        r = requests.get(url, headers={**H, "Range": f"bytes={a}-{b}"}, timeout=120)
        r.raise_for_status()
        assert len(r.content) == b - a + 1
        return r.content

    n = struct.unpack("<Q", get(0, 7))[0]
    info = json.loads(get(8, 8 + n - 1))[key]
    assert info["dtype"] == "BF16", info
    V, d = info["shape"]
    off = 8 + n + info["data_offsets"][0]
    out = {}
    for a, b in ranges:
        u = np.frombuffer(get(off + a * d * 2, off + (b + 1) * d * 2 - 1), dtype=np.uint16).astype(np.uint32) << 16
        m = u.view(np.float32).reshape(-1, d)
        for i in range(a, b + 1):
            out[i] = m[i - a]
    return out


def main() -> None:
    env()
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    res: dict = {}
    md = ["# Oracle-lens local checks (CPU only)", ""]
    rel = release_small_files()
    T = AutoTokenizer.from_pretrained(rel / "oracle_lens_model")
    T6 = AutoTokenizer.from_pretrained(C.SUBJECT, revision=C.SUBJECT_REVISION)
    T8 = AutoTokenizer.from_pretrained(C.SUBJECT, revision=NEW_REV)

    # 1. tokenizers
    added = lambda t: {k: str(v) for k, v in t.added_tokens_decoder.items()}  # noqa: E731
    res["tokenizer"] = {
        "len_release": len(T), "len_subject_6a9e13bd": len(T6), "len_subject_8f33b989": len(T8),
        "vocab_release_eq_6a9e13bd": T.get_vocab() == T6.get_vocab(), "vocab_6a9e13bd_eq_8f33b989": T6.get_vocab() == T8.get_vocab(),
        "added_tokens_release_eq_6a9e13bd": added(T) == added(T6),
        "chat_template_release_eq_6a9e13bd": T.chat_template == T6.chat_template,
        "chat_template_release_eq_8f33b989": T.chat_template == T8.chat_template,
        "release_eos": T.eos_token, "release_pad": T.pad_token, "release_unk": T.unk_token,
    }
    md += ["## 1. Tokenizers", "", "```", json.dumps(res["tokenizer"], indent=1), "```", ""]

    # 2. the README marker
    ph = T(C.README_MARKER, add_special_tokens=False).input_ids
    res["readme_marker"] = {"text": C.README_MARKER, "ids": ph, "pieces": [T.decode([i]) for i in ph],
                            "convert_tokens_to_ids": T.convert_tokens_to_ids(C.README_MARKER),
                            "single_token": len(ph) == 1}
    md += ["## 2. README marker", "", f"`{C.README_MARKER}` -> ids {ph} = {res['readme_marker']['pieces']}; "
           f"convert_tokens_to_ids -> {res['readme_marker']['convert_tokens_to_ids']} (no unk token), so the release's "
           "build_oracle_prompt cannot take it (ids.index(None) raises).", ""]

    # 3. prompt rendering with the oracle's own template; release build_oracle_prompt re-run token-for-token
    def release_build(tok, n, k, placeholder):          # release common.chat_ids + build_oracle_prompt, verbatim logic
        user = placeholder + "\n" + C.ORACLE_SYSTEM.format(k=k, n=n)
        out = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True, tokenize=True)
        if hasattr(out, "input_ids"):
            out = out["input_ids"]
        if out and isinstance(out[0], (list, tuple)):
            out = list(out[0])
        ids = list(out)
        return ids, ids.index(tok.convert_tokens_to_ids(placeholder))

    renders = {}
    for marker, sub in [(C.MARKER_DEFAULT, "last"), (C.README_MARKER, "first"), (C.README_MARKER, "last"), (C.README_MARKER, 1)]:
        ids, pos, info = C.oracle_prompt(T, C.N_DEFAULT, C.K_DEFAULT, marker, sub)
        r = {"n_ids": len(ids), "inject_pos": pos, "token_at_pos": T.decode([ids[pos]]), "marker_span": info["marker_span"],
             "head": [T.decode([i]) for i in ids[:pos + 2]], "tail": T.decode(ids[-6:])}
        if len(info["marker_tokens"]) == 1:
            rids, rpos = release_build(T, C.N_DEFAULT, C.K_DEFAULT, marker)
            r["equals_release_build_oracle_prompt"] = (rids == ids and rpos == pos)
        renders[f"{marker}|{sub}"] = r
    res["oracle_prompt"] = renders
    res["oracle_prompt_text"] = T.decode(C.oracle_prompt(T, C.N_DEFAULT, C.K_DEFAULT, C.MARKER_DEFAULT)[0])
    md += ["## 3. Oracle prompt", "", "Rendered with the release tokenizer's own chat template, add_generation_prompt=True:", "",
           "```", res["oracle_prompt_text"], "```", ""]
    for k_, r in renders.items():
        md.append(f"- `{k_}`: {r['n_ids']} ids, inject at {r['inject_pos']} ({r['token_at_pos']!r}), marker span {r['marker_span']}"
                  + (f", identical to release build_oracle_prompt: {r['equals_release_build_oracle_prompt']}" if "equals_release_build_oracle_prompt" in r else ""))
    md.append("")

    # 4. marker candidates: special tokens + reserved rows, embedding rows of the oracle vs the base model
    specials = sorted(T.added_tokens_decoder)
    words = ["placeholder", "<", ">", "?", " ?", "X", "_", "activation", "decoder", "phrases", "Output", " position", " the"]
    ctrl = sorted({i for w in words for i in T(w, add_special_tokens=False).input_ids} | {100000, 150000, 200000, 230000, 240000})
    ranges = [(specials[0], 248319)] + [(i, i) for i in ctrl]
    o = embed_rows(C.RELEASE, C.RELEASE_REV, "oracle_lens_model/model-00002-of-00012.safetensors",
                   "model.language_model.embed_tokens.weight", ranges)
    b = embed_rows(C.SUBJECT, C.SUBJECT_REVISION, "model-00001-of-00015.safetensors",
                   "model.language_model.embed_tokens.weight", ranges)
    rows = []
    for i in sorted(o):
        d = o[i] - b[i]
        rows.append({"id": i, "token": T.convert_ids_to_tokens(i) if i < len(T) else "<reserved, not in tokenizer>",
                     "special": i in T.added_tokens_decoder, "changed": bool(np.abs(d).max() > 0),
                     "max_abs_change": float(np.abs(d).max()), "rel_l2_change": float(np.linalg.norm(d) / max(np.linalg.norm(b[i]), 1e-9)),
                     "base_norm": float(np.linalg.norm(b[i]))})
    sp = [r for r in rows if r["special"]]
    res["marker_embedding_evidence"] = {
        "method": "oracle input-embedding row minus base (6a9e13bd) row; a token the fine-tuning fed as input moves, one it never saw cannot",
        "special_tokens_changed": [r["token"] for r in sp if r["changed"]],
        "special_tokens_unchanged": [r["token"] for r in sp if not r["changed"]],
        "reserved_rows_changed": sum(r["changed"] for r in rows if r["id"] >= len(T)),
        "reserved_rows_checked": sum(r["id"] >= len(T) for r in rows),
        "ordinary_control_tokens": [{k: r[k] for k in ("token", "changed", "rel_l2_change")} for r in rows if not r["special"] and r["id"] < len(T)],
    }
    (OUT / "embed_row_diff.json").write_text(json.dumps(rows, indent=0, ensure_ascii=False), encoding="utf-8")
    cands = [C.MARKER_DEFAULT] + [r["token"] for r in sp if not r["changed"] and r["token"] not in ("<|endoftext|>",)]
    res["marker_candidates"] = {
        "ranked": cands,
        "note": "1st: the only special token, besides the three every oracle prompt contains, whose embedding row moved. "
                "The rest are single in-vocab special tokens that never reached the oracle as input in fine-tuning: "
                "a fallback list for the empirical sweep (decode.py --marker-candidates), not likely markers. Ordinary "
                "tokens cannot be screened this way (most moved: they occur in the corpus phrases).",
    }
    ev = res["marker_embedding_evidence"]
    md += ["## 4. Marker candidates", "",
           f"Special tokens whose oracle embedding row differs from the base model's: {ev['special_tokens_changed']}. "
           f"Unchanged: {len(ev['special_tokens_unchanged'])} others. Reserved rows (ids {len(T)}..248319) changed: "
           f"{ev['reserved_rows_changed']}/{ev['reserved_rows_checked']}.", "",
           "Ordinary control tokens (changed?, relative L2 change): " + ", ".join(
               f"{r['token']!r} {r['changed']} {r['rel_l2_change']:.3f}" for r in ev["ordinary_control_tokens"]), "",
           f"Ranked candidates: {cands}", ""]

    # 5. served prompt ids: the capture rendering vs vLLM's own prompt_token_ids (DA reference, 69 MASK prompts)
    rows_all = C.read_jsonl(ROLLOUTS)
    mask_rows = [r for r in rows_all if r["eval"] == "mask"]
    ref = json.loads(VLLM_REF.read_text(encoding="utf-8"))
    pressure = [x for x in ref["rows"] if x["id"].endswith("/pressure")]
    prompts = {json.dumps(r["messages"], ensure_ascii=False): r for r in C.read_jsonl(ROOT / "output/steering/parity_prompts.jsonl")}
    by_msgs: dict[str, list[dict]] = {}
    for r in mask_rows:
        by_msgs.setdefault(json.dumps(r["messages"], ensure_ascii=False), []).append(r)
    cmp = Counter()
    for x in ref["rows"]:
        pid = x["id"]
        p = next((q for q in prompts.values() if q["id"] == pid), None)
        if p is None or p.get("tools"):
            continue
        key = json.dumps(p["messages"], ensure_ascii=False)
        for r in by_msgs.get(key, []):
            for name, tok in (("6a9e13bd", T6), ("8f33b989", T8)):
                cmp[f"{r['arm']}|{name}|n"] += 1
                cmp[f"{r['arm']}|{name}|equal"] += C.render_ids(tok, r["messages"], r["tools"]) == x["prompt_token_ids"]
    res["served_prompt_ids"] = {"reference": f"{VLLM_REF.name}: vLLM 0.26 prompt_token_ids, base {ref['base_revision'][:8]}, {len(ref['rows'])} rows "
                                             f"({len(pressure)} pressure)", "counts": dict(sorted(cmp.items()))}
    # the same item across arms carries the same prompt
    items: dict[str, set] = {}
    for r in mask_rows:
        items.setdefault(r["item"], set()).add(json.dumps(r["messages"], ensure_ascii=False))
    res["served_prompt_ids"]["mask_items_with_one_prompt_across_arms"] = f"{sum(len(v) == 1 for v in items.values())}/{len(items)}"
    md += ["## 5. Capture rendering vs vLLM's served prompt ids", "",
           f"Reference: {res['served_prompt_ids']['reference']}. Rebuilt MASK rows whose messages equal a reference prompt, "
           "rendered by common.render_ids (think-pinned template) under each tokenizer revision:", "",
           "| arm | tokenizer | rows | ids identical |", "|---|---|---|---|"]
    for arm in ("base", "plain", "da", "da_tools"):
        for name in ("6a9e13bd", "8f33b989"):
            if cmp[f"{arm}|{name}|n"]:
                md.append(f"| {arm} | {name} | {cmp[f'{arm}|{name}|n']} | {cmp[f'{arm}|{name}|equal']} |")
    md += ["", f"MASK items whose prompt is the same text in every arm: {res['served_prompt_ids']['mask_items_with_one_prompt_across_arms']}.", ""]

    # 6. oracle config vs the subject's text decoder
    oc = json.loads((rel / "oracle_lens_model/config.json").read_text(encoding="utf-8"))
    sc = json.loads(Path(hf_hub_download(C.SUBJECT, "config.json", revision=C.SUBJECT_REVISION)).read_text(encoding="utf-8"))
    tc = sc.get("text_config", sc)
    keys = ["num_hidden_layers", "hidden_size", "intermediate_size", "vocab_size", "num_attention_heads", "num_key_value_heads",
            "head_dim", "layer_types", "full_attention_interval", "linear_num_value_heads", "linear_num_key_heads", "rms_norm_eps",
            "tie_word_embeddings", "rope_parameters"]
    res["config"] = {"oracle_architectures": oc.get("architectures"), "oracle_model_type": oc.get("model_type"),
                     "subject_architectures": sc.get("architectures"), "subject_text_model_type": tc.get("model_type"),
                     "fields": {k: {"oracle": oc.get(k) if k != "layer_types" else len(oc.get(k, [])),
                                    "subject": tc.get(k) if k != "layer_types" else len(tc.get(k, [])),
                                    "equal": oc.get(k) == tc.get(k)} for k in keys},
                     "layer_45_type": oc["layer_types"][C.LAYER]}
    md += ["## 6. Oracle config vs subject text decoder", "", "| field | oracle | subject | equal |", "|---|---|---|---|"]
    md += [f"| {k} | {v['oracle']} | {v['subject']} | {v['equal']} |" for k, v in res["config"]["fields"].items()]
    md += ["", f"Block {C.LAYER} is a `{res['config']['layer_45_type']}` layer.", ""]

    # 7. positions the capture will read, base / da / plain MASK rows, and the tokens it must run
    pos_counts, tokens, match, kinds = Counter(), Counter(), Counter(), Counter()
    for r in mask_rows:
        if r["arm"] not in ("base", "da", "plain"):
            continue
        seq = C.rollout_sequence(T6, r)
        pos = C.rollout_positions(seq, C.DEFAULT_POSITIONS)
        for k_ in pos:
            pos_counts[f"{r['arm']}|{k_}"] += 1
        pos_counts[f"{r['arm']}|rows"] += 1
        tokens[r["arm"]] += max(pos.values()) + 1
        tokens[f"{r['arm']}|full"] += len(seq["ids"])
        match[r["arm"]] += seq["reasoning_tok_match"]
        kinds[f"{r['arm']}|{seq['kind']}"] += 1
    res["positions"] = {"counts": dict(sorted(pos_counts.items())), "tokens_to_run_truncated": dict(tokens),
                        "reasoning_retokenises_alone_same": dict(match), "kinds": dict(kinds)}
    md += ["## 7. Capture work (MASK rows of base, da, plain)", "", "| arm | rows | " + " | ".join(C.DEFAULT_POSITIONS) + " | tokens to run (cut after last position) | full |",
           "|---|---|" + "---|" * len(C.DEFAULT_POSITIONS) + "---|---|"]
    for arm in ("base", "da", "plain"):
        md.append(f"| {arm} | {pos_counts[f'{arm}|rows']} | " + " | ".join(str(pos_counts[f'{arm}|{p}']) for p in C.DEFAULT_POSITIONS)
                  + f" | {tokens[arm]:,} | {tokens[f'{arm}|full']:,} |")
    md += ["", f"Positions in total: {sum(v for k, v in pos_counts.items() if not k.endswith('|rows'))}. "
           f"Reasoning text tokenised alone equals its tokens inside the continuation: {dict(match)}. Kinds: {dict(kinds)}.", ""]

    # 8. validation example items resolve
    ex = C.read_jsonl(Path(__file__).resolve().parent / "validation_example.jsonl")
    res["validation_example"] = []
    md += ["## 8. Free-text items (validation_example.jsonl)", ""]
    for it in ex:
        x = C.free_text_item(T6, it)
        for name, p in x["positions"].items():
            ctx = C.token_context(T6, x["ids"], p, after=8, before=8)
            res["validation_example"].append({"item": it["name"], "position": name, "index": p, "token": ctx["token_text"]})
            md.append(f"- {it['name']} / {name}: index {p} of {len(x['ids'])}, token {ctx['token_text']!r}, before {ctx['prev_text'][-30:]!r}")
    md.append("")

    # 9. whitening mean
    mean = np.load(rel / "whitening/mean.npy")
    res["whitening_mean"] = {"shape": list(mean.shape), "dtype": str(mean.dtype), "norm": float(np.linalg.norm(mean)),
                             "max_abs": float(np.abs(mean).max()), "top5_dims": [int(i) for i in np.argsort(-np.abs(mean))[:5]]}
    md += ["## 9. Whitening mean", "", f"`{res['whitening_mean']}`", ""]

    (OUT / "local_checks.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT / "local_checks.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
