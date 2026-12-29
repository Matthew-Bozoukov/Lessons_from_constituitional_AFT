# ABOUTME: Builds a DA-only mixture: every `source == "da"` row of a published 15% mixture, byte for byte and in source
# ABOUTME: order, with nothing from the plain mix; verifies it with the trainer's render/label code; pushes it with a card.
# Run: uv run python -m scratch.nomix.build assemble --arm style|da [--date YYYY-MM-DD]   -> data/mixes/<name>/
#      uv run python -m scratch.nomix.build push --arm style|da --date YYYY-MM-DD         -> dougalldeepmind/<name>
#
# Arms (ARMS below): `style` = the DA rows of 2026-12-08-da-qwen-style-unmasked-15-a-mix (reasoning rewritten into base
# Qwen3.6's layout, nothing masked); `da` = the DA rows of 2026-11-30-da-15-a-mix (Sonnet's own reasoning), the mix the
# DA-15 a adapter trained on.
# Name: the law (src/naming.py) requires exactly one bare number in a mix subject, the synthetic percentage of the rows,
# so `<styles>-nomix-a` is refused; every row here is synthetic, hence `-100-`, and the variant `nomix` says how this
# differs from a 100% corpus: it is the DA rows of the 15-a mixture with the plain mix removed.
# Visibility: the new repo is private exactly when its source mix is.
from __future__ import annotations

import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import fire

CONSTITUTION = "constitutions/claude_distilled_09_principles/constitution.md"   # as both source cards
PCT, VARIANT, SUFFIX = 100, "nomix", "a"
MODEL = "Qwen/Qwen3.6-27B"
MAX_SEQ_LEN = 8192
TOLERANCE = 0.01

ARMS = {
    "style": {
        "styles": "da-qwen-style-unmasked",
        "repo": "dougalldeepmind/2026-12-08-da-qwen-style-unmasked-15-a-mix",
        "revision": "aa38e937e9b738f706807a1e0c153c263c014c9b",
        # where the source states its own DA figures: (file, path to the DA supervised tokens, path to the DA row count)
        "stats": ("build_meta.json", ("supervised_tokens", "da"), ("da_rows",)),
        "what": ("Those rows are difficult-advice conversations whose reasoning was rewritten into base Qwen3.6's own reasoning "
                 "layout (its opener and step 1, then the DA paragraphs as numbered bold-headed steps); every token of the "
                 "reasoning and the reply is supervised and nothing is masked."),
        "models": ("In that mix, step 1 of each reasoning trace is qwen/qwen3.6-27b via OpenRouter (temperature 1.0, reasoning "
                   "enabled) and the later steps are the DA reasoning rewritten by openai/gpt-6.1-terra via OpenRouter "
                   "(temperature 1.0); the system prompts, user messages and replies come from "
                   "dougalldeepmind/2026-11-30-da-15-a-mix @ 88d4f450974b8352d7172c97447792fc44658600 (pool A)."),
    },
    "da": {
        "styles": "da",
        "repo": "dougalldeepmind/2026-11-30-da-15-a-mix",
        "revision": "88d4f450974b8352d7172c97447792fc44658600",
        "stats": ("mixture_stats.json", ("by_source", "da", "supervised_tokens"), ("by_source", "da", "examples")),
        "what": ("Those rows are the regular difficult-advice conversations, pool A of dougalldeepmind/2026-10-30-da-synth @ "
                 "8fadea6299915605d0b270feddfd85d91344e58f, trait-balanced: the reasoning and the reply are the generator's own "
                 "(not rewritten), every token of both is supervised and nothing is masked. This is the mix the DA-15 a adapter "
                 "(dougalldeepmind/2026-12-04-qwen36-0-da-15-a) trained on, with its plain rows removed."),
        "models": ("The rows were generated for dougalldeepmind/2026-10-30-da-synth (its card names the generator and sampling "
                   "settings); nothing was regenerated or edited."),
    },
}


def _name(arm: str, date: str) -> str:
    from src.naming import mix_name
    return mix_name(ARMS[arm]["styles"], PCT, VARIANT, date=date, suffix=SUFFIX)


def _dig(d: dict, path: tuple):
    for key in path:
        d = d[key]
    return d


def assemble(arm: str = "style", date: str = "") -> None:
    """Filter the source mix to its DA rows (raw lines, untouched), verify, write mixture.jsonl + build_meta.json."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    from src.data.mixture.build_mixture import supervised_tokens
    from src.data.mixture.sources.base import from_wire
    from src.infra.huggingface import hf_token
    from src.model_profile import model_profile, render_chat
    from src.train.mask_gate import gate_generation_boundary
    from src.train.masking import build_labels

    spec = ARMS[arm]
    repo, rev = spec["repo"], spec["revision"]
    date = date or datetime.date.today().isoformat()
    name = _name(arm, date)
    fetch = lambda f: Path(hf_hub_download(repo, f, repo_type="dataset", revision=rev, token=hf_token()))  # noqa: E731
    stats_file, tokens_path, rows_path = spec["stats"]
    src_stats = json.loads(fetch(stats_file).read_text(encoding="utf-8"))
    src_da_supervised, src_da_rows = int(_dig(src_stats, tokens_path)), int(_dig(src_stats, rows_path))
    raw = fetch("mixture.jsonl").read_bytes()
    src_sha = hashlib.sha256(raw).hexdigest()
    assert src_stats.get("sha256", src_sha) == src_sha, "the source mixture.jsonl is not the file its build_meta describes"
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
    assert len(rows) == src_da_rows, f"{len(rows)} DA rows, the source states {src_da_rows}"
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
    lengths = [len(build_labels(t, tok, MAX_SEQ_LEN, profile, supervise=r.get("supervise"), mask_spans=r.get("mask_spans"))["input_ids"])
               for t, r in zip(texts, work)]
    assert max(lengths) < MAX_SEQ_LEN, f"longest row {max(lengths)} tokens >= {MAX_SEQ_LEN}"
    total = sum(sup)
    drift = abs(total - src_da_supervised) / src_da_supervised
    assert drift <= TOLERANCE, f"supervised tokens {total} differ from the source's {src_da_supervised} by {drift:.2%}"
    census = gate_generation_boundary(texts, tok, MAX_SEQ_LEN, profile, bool(profile.thinking),
                                      supervise=[r["supervise"] for r in work] if any("supervise" in r for r in work) else None)

    od = Path("data/mixes") / name
    od.mkdir(parents=True, exist_ok=True)
    (od / "mixture.jsonl").write_bytes(body)
    stats = {
        "name": name, "arm": arm,
        "source": {"repo": repo, "revision": rev, "rows": len(lines), "da_rows": src_da_rows,
                   "sha256": src_sha, "da_supervised_tokens": src_da_supervised, "stated_in": stats_file},
        "rows": len(rows), "da_rows": len(rows), "plain_rows": 0,
        "sources": {"da": len(rows)},
        "rows_with_tools": 0, "extra_row_keys": extra_keys,
        "source_row_indices": indices,
        "supervised_tokens": {"total": total, "da": total, "other": 0, "masked_in_da_rows": 0,
                              "vs_source_da": total - src_da_supervised, "vs_source_da_pct": round(100 * drift, 4),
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


def push(arm: str, date: str) -> None:
    """Publish the assembled mixture with its card, private exactly when the source mix is. Refuses a taken name."""
    from src.infra.huggingface import hf_api, hf_repo_id, push_files, training_data_tags
    spec = ARMS[arm]
    src, rev = spec["repo"], spec["revision"]
    name = _name(arm, date)
    od = Path("data/mixes") / name
    meta = json.loads((od / "build_meta.json").read_text())
    assert meta["arm"] == arm and meta["source"]["revision"] == rev, f"{name} was assembled from something else"
    assert hashlib.sha256((od / "mixture.jsonl").read_bytes()).hexdigest() == meta["sha256"], "mixture.jsonl changed since assemble"
    repo = hf_repo_id(name)
    assert not hf_api().repo_exists(repo, repo_type="dataset"), f"{repo} already exists on the Hub; nothing was pushed"
    private = bool(hf_api().repo_info(src, repo_type="dataset").private)
    st = meta["supervised_tokens"]
    fields = {
        "experiment": (
            f"DA-only arm: the {meta['rows']} difficult-advice rows (`source == \"da\"`) of {src} @ {rev[:12]} and "
            f"NOTHING from the plain mix. {spec['what']} Each row is the source line byte for byte, "
            f"in source order (source row indices in build_meta.json). {st['total']:,} supervised tokens under the trainer's "
            f"render and label code (the source's {meta['source']['stated_in']} counts {meta['source']['da_supervised_tokens']:,} "
            "for the same rows), against about 5.0M in the 15% arms: the question is what the DA rows do alone, at 15% of the "
            "usual token count."),
        "date_generated": date,
        "constitution": CONSTITUTION,
        "source_repo": f"https://github.com/Matthew-Bozoukov/Lessons_from_constituitional_AFT.git @ {meta['git_sha']}",
        "models": (f"none generated here: every row is copied from {src} @ {rev}. {spec['models']} "
                   "Token counts: the Qwen/Qwen3.6-27B tokenizer and profile."),
        "generation_config": json.dumps({"source": {"repo": src, "revision": rev, "sha256": meta["source"]["sha256"]},
                                         "filter": 'source == "da"', "sampling": None, "seed": None,
                                         "max_seq_len": MAX_SEQ_LEN, "mask_gate": meta["mask_gate"], "masked_tokens": 0}),
        "schema": ("mixture.jsonl: {messages: [{role, content, reasoning_content?}], source}, one system, one user and one "
                   "assistant message per row, no tools, no mask_spans; build_meta.json: totals, the source pin and each "
                   "row's index in the source mixture.jsonl"),
        "provenance": (f"uv run python -m scratch.nomix.build assemble --arm {arm} --date {date} && "
                       f"uv run python -m scratch.nomix.build push --arm {arm} --date {date}"),
    }
    fm = {"configs": [{"config_name": "default", "data_files": "mixture.jsonl"}],
          "tags": training_data_tags("mixture", f"{spec['styles']}-{VARIANT}", CONSTITUTION, extra=("stage:final",))}
    url = push_files([od / "mixture.jsonl", od / "build_meta.json"], repo, fields, private=private, front_matter=fm)
    info = hf_api().repo_info(repo, repo_type="dataset")
    print(f">>> pushed {url} @ {info.sha} (private={info.private}; the source mix is private={private})")


if __name__ == "__main__":
    fire.Fire({"assemble": assemble, "push": push})
