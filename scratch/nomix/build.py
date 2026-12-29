# ABOUTME: Builds the DA-only mixture: the 554 `source == "da"` rows of 2026-12-08-da-qwen-style-unmasked-15-a-mix, byte for
# ABOUTME: byte and in source order, with nothing from the plain mix; verifies it with the trainer's render/label code; pushes.
# Run: uv run python -m scratch.nomix.build assemble [--date YYYY-MM-DD]   -> data/mixes/<date>-da-qwen-style-unmasked-100-nomix-a-mix/
#      uv run python -m scratch.nomix.build push --date YYYY-MM-DD         -> dougalldeepmind/<date>-da-qwen-style-unmasked-100-nomix-a-mix
#
# Name: the law (src/naming.py) requires exactly one bare number in a mix subject, the synthetic percentage of the rows,
# so the requested `da-qwen-style-unmasked-nomix-a` is refused; every row here is synthetic, hence `-100-`, and the
# variant `nomix` says how this differs from a 100% corpus: it is the DA rows of the 15-a mixture with the plain mix removed.
from __future__ import annotations

import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import fire

SRC_REPO = "dougalldeepmind/2026-12-08-da-qwen-style-unmasked-15-a-mix"
SRC_REV = "aa38e937e9b738f706807a1e0c153c263c014c9b"
SRC_DA_SUPERVISED = 748_716            # build_meta.json of the source mix: supervised_tokens.da
SRC_DA_ROWS = 554
CONSTITUTION = "constitutions/claude_distilled_09_principles/constitution.md"   # as the source card
STYLES, PCT, VARIANT, SUFFIX = "da-qwen-style-unmasked", 100, "nomix", "a"
MODEL = "Qwen/Qwen3.6-27B"
MAX_SEQ_LEN = 8192
TOLERANCE = 0.01


def _name(date: str) -> str:
    from src.naming import mix_name
    return mix_name(STYLES, PCT, VARIANT, date=date, suffix=SUFFIX)


def assemble(date: str = "") -> None:
    """Filter the source mix to its DA rows (raw lines, untouched), verify, write mixture.jsonl + build_meta.json."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    from src.data.mixture.build_mixture import supervised_tokens
    from src.data.mixture.sources.base import from_wire
    from src.model_profile import model_profile, render_chat
    from src.train.mask_gate import gate_generation_boundary
    from src.train.masking import build_labels

    date = date or datetime.date.today().isoformat()
    name = _name(date)
    src = Path(hf_hub_download(SRC_REPO, "mixture.jsonl", repo_type="dataset", revision=SRC_REV))
    src_meta = json.loads(Path(hf_hub_download(SRC_REPO, "build_meta.json", repo_type="dataset", revision=SRC_REV)).read_text())
    assert src_meta["supervised_tokens"]["da"] == SRC_DA_SUPERVISED and src_meta["da_rows"] == SRC_DA_ROWS, src_meta
    raw = src.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == src_meta["sha256"], "the source mixture.jsonl is not the file its build_meta describes"
    lines = raw.split(b"\n")
    assert lines[-1] == b"", "the source file does not end with a newline"
    lines = lines[:-1]
    kept, indices = [], []
    for n, line in enumerate(lines):
        if json.loads(line).get("source") == "da":
            kept.append(line)
            indices.append(n)
    body = b"".join(line + b"\n" for line in kept)

    # Checks on the rows as written.
    rows = [json.loads(line) for line in kept]
    assert len(rows) == SRC_DA_ROWS, f"{len(rows)} DA rows, expected {SRC_DA_ROWS}"
    assert all(r["source"] == "da" for r in rows)
    extra_keys = sorted({k for r in rows for k in r} - {"messages", "source"})
    assert not any("tools" in r for r in rows), "a DA row carries a tool block"
    assert not any(m.get("tool_calls") or m["role"] == "tool" for r in rows for m in r["messages"]), "a DA row carries a tool call"
    assert all(a == b for a, b in zip(kept, (lines[i] for i in indices))), "a kept line differs from its source line"
    assert indices == sorted(indices), "order differs from the source"

    tok = AutoTokenizer.from_pretrained(MODEL)
    profile = model_profile(MODEL)
    work = [from_wire(r) for r in rows]          # what the trainer's wire_copy hands the loader
    sup = [supervised_tokens(tok, profile, r, MAX_SEQ_LEN) for r in work]
    texts = [render_chat(tok, r["messages"], r.get("tools"), render_kwargs=profile.render_kwargs) for r in work]
    lengths = [len(build_labels(t, tok, MAX_SEQ_LEN, profile)["input_ids"]) for t in texts]
    assert max(lengths) < MAX_SEQ_LEN, f"longest row {max(lengths)} tokens >= {MAX_SEQ_LEN}"
    total = sum(sup)
    drift = abs(total - SRC_DA_SUPERVISED) / SRC_DA_SUPERVISED
    assert drift <= TOLERANCE, f"supervised tokens {total} differ from the source's {SRC_DA_SUPERVISED} by {drift:.2%}"
    census = gate_generation_boundary(texts, tok, MAX_SEQ_LEN, profile, bool(profile.thinking))

    od = Path("data/mixes") / name
    od.mkdir(parents=True, exist_ok=True)
    (od / "mixture.jsonl").write_bytes(body)
    stats = {
        "name": name,
        "source": {"repo": SRC_REPO, "revision": SRC_REV, "rows": len(lines), "da_rows": src_meta["da_rows"],
                   "sha256": src_meta["sha256"], "da_supervised_tokens": SRC_DA_SUPERVISED},
        "rows": len(rows), "da_rows": len(rows), "plain_rows": 0,
        "sources": {"da": len(rows)},
        "rows_with_tools": 0, "extra_row_keys": extra_keys,
        "source_row_indices": indices,
        "supervised_tokens": {"total": total, "da": total, "other": 0, "masked_in_da_rows": 0,
                              "vs_source_da": total - SRC_DA_SUPERVISED, "vs_source_da_pct": round(100 * drift, 4),
                              "per_row_mean": round(total / len(rows), 1), "per_row_min_max": [min(sup), max(sup)]},
        "rendered_tokens": {"total": sum(lengths), "longest_row": max(lengths), "max_seq_len": MAX_SEQ_LEN},
        "realised_da_pct": 100.0,
        "model_profile": MODEL, "mask_gate": "passed",
        "census": {k: v for k, v in census.items() if not isinstance(v, (list, dict))},
        "sha256": hashlib.sha256(body).hexdigest(),
        "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip(),
        "command": "uv run python -m scratch.nomix.build " + " ".join(sys.argv[1:]),
    }
    (od / "build_meta.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "source_row_indices"}, indent=1))


def push(date: str, private: bool = False) -> None:
    """Publish the assembled mixture with its card. Refuses a name that already exists on the Hub."""
    from src.infra.huggingface import hf_api, hf_repo_id, push_files, training_data_tags
    name = _name(date)
    od = Path("data/mixes") / name
    meta = json.loads((od / "build_meta.json").read_text())
    assert hashlib.sha256((od / "mixture.jsonl").read_bytes()).hexdigest() == meta["sha256"], "mixture.jsonl changed since assemble"
    repo = hf_repo_id(name)
    assert not hf_api().repo_exists(repo, repo_type="dataset"), f"{repo} already exists on the Hub; nothing was pushed"
    st = meta["supervised_tokens"]
    fields = {
        "experiment": (
            f"DA-only arm: the {meta['rows']} difficult-advice rows (`source == \"da\"`) of {SRC_REPO} @ {SRC_REV[:12]} and "
            "NOTHING from the plain mix. Those rows are difficult-advice conversations whose reasoning was rewritten into base "
            "Qwen3.6's own reasoning layout (its opener and step 1, then the DA paragraphs as numbered bold-headed steps); every "
            "token of the reasoning and the reply is supervised and nothing is masked. Each row is the source line byte for byte, "
            f"in source order (source row indices in build_meta.json). {st['total']:,} supervised tokens under the trainer's "
            f"render and label code (the source's build_meta counts {SRC_DA_SUPERVISED:,} for the same rows), against about "
            "5.0M in the 15% arms: the question is what the DA rows do alone, at 15% of the usual token count."),
        "date_generated": date,
        "constitution": CONSTITUTION,
        "source_repo": f"https://github.com/Matthew-Bozoukov/Lessons_from_constituitional_AFT.git @ {meta['git_sha']}",
        "models": (f"none generated here: every row is copied from {SRC_REPO} @ {SRC_REV}. In that mix, step 1 of each "
                   "reasoning trace is qwen/qwen3.6-27b via OpenRouter (temperature 1.0, reasoning enabled) and the later "
                   "steps are the DA reasoning rewritten by openai/gpt-6.1-terra via OpenRouter (temperature 1.0); the "
                   "system prompts, user messages and replies come from dougalldeepmind/2026-11-30-da-15-a-mix @ "
                   "88d4f450974b8352d7172c97447792fc44658600 (pool A). Token counts: the Qwen/Qwen3.6-27B tokenizer and profile."),
        "generation_config": json.dumps({"source": {"repo": SRC_REPO, "revision": SRC_REV, "sha256": meta["source"]["sha256"]},
                                         "filter": 'source == "da"', "sampling": None, "seed": None,
                                         "max_seq_len": MAX_SEQ_LEN, "mask_gate": meta["mask_gate"], "masked_tokens": 0}),
        "schema": ("mixture.jsonl: {messages: [{role, content, reasoning_content?}], source}, one system, one user and one "
                   "assistant message per row, no tools, no mask_spans; build_meta.json: totals, the source pin and each "
                   "row's index in the source mixture.jsonl"),
        "provenance": (f"uv run python -m scratch.nomix.build assemble --date {date} && "
                       f"uv run python -m scratch.nomix.build push --date {date}"),
    }
    fm = {"configs": [{"config_name": "default", "data_files": "mixture.jsonl"}],
          "tags": training_data_tags("mixture", f"{STYLES}-{VARIANT}", CONSTITUTION, extra=("stage:final",))}
    url = push_files([od / "mixture.jsonl", od / "build_meta.json"], repo, fields, private=private, front_matter=fm)
    info = hf_api().repo_info(repo, repo_type="dataset")
    print(f">>> pushed {url} @ {info.sha} (private={info.private})")


if __name__ == "__main__":
    fire.Fire({"assemble": assemble, "push": push})
