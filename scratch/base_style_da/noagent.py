# ABOUTME: "DA in base style" on the plain-noagent base: the 2026-12-10 da-15-noagent mix with each DA row's reasoning swapped for the
# ABOUTME: rewrite already published in 2026-12-07-da-qwen-style-15-a-mix (base opener + step 1 masked), plus that mix's pool-C top-ups.
# Run: uv run python -m scratch.base_style_da.noagent assemble [--date YYYY-MM-DD]  -> data/mixes/<date>-da-qwen-style-15-noagent-mix/
#      uv run python -m scratch.base_style_da.noagent push --date YYYY-MM-DD       -> dougalldeepmind/<date>-da-qwen-style-15-noagent-mix
#
# Nothing is generated: the rewritten reasoning and the masked head come from the published style mix (keyed by system + user
# prompt, the pattern of scratch/da_glm_style/run.py assemble --suffix noagent). mask_spans are character offsets into the
# RENDERED text, so they are recomputed on the new row's rendering and checked per row with the labels the run will build.
from __future__ import annotations

import collections
import datetime
import hashlib
import json
import statistics
import subprocess
from pathlib import Path

import fire

SRC_REPO, SRC_REV = "dougalldeepmind/2026-12-10-da-15-noagent-mix", "95692bde"
STYLE_REPO, STYLE_REV = "dougalldeepmind/2026-12-07-da-qwen-style-15-a-mix", "686fc3b6"
CONSTITUTION = "constitutions/claude_distilled_09_principles/constitution.md"
STEM, PCT, SUFFIX = "da-qwen-style", 15, "noagent"
MAX_SEQ_LEN = 8192
BASE_MODEL = "Qwen/Qwen3.6-27B"


def load_jsonl(path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def hub_rows(repo: str, rev: str) -> tuple[list[dict], str]:
    """The mixture rows and the exact commit sha they came from."""
    from huggingface_hub import HfApi, hf_hub_download
    sha = HfApi().dataset_info(repo, revision=rev).sha
    return load_jsonl(hf_hub_download(repo, "mixture.jsonl", repo_type="dataset", revision=sha)), sha


def key(r: dict) -> tuple[str, str]:
    m = r["messages"]
    return (next((x["content"] for x in m if x["role"] == "system"), ""), next(x["content"] for x in m if x["role"] == "user"))


def assistant(r: dict) -> dict:
    return next(x for x in r["messages"] if x["role"] == "assistant")


def assemble(date: str = "") -> None:
    from transformers import AutoTokenizer
    from src.data.mixture.build_mixture import supervised_tokens
    from src.data.mixture.sources.base import to_wire
    from src.model_profile import model_profile, render_chat
    from src.naming import mix_name
    from src.train.mask_gate import gate_generation_boundary
    from src.train.masking import build_labels
    date = date or datetime.date.today().isoformat()
    name = mix_name(STEM, PCT, date=date, suffix=SUFFIX)
    mix, src_sha = hub_rows(SRC_REPO, SRC_REV)
    style, style_sha = hub_rows(STYLE_REPO, STYLE_REV)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    profile = model_profile(BASE_MODEL)
    render = lambda r: render_chat(tok, r["messages"], r.get("tools"), render_kwargs=profile.render_kwargs)  # noqa: E731

    # The style mix's DA rows: rewritten reasoning + the masked head, read off ITS rendering through its own mask_spans.
    by_key: dict[tuple[str, str], dict] = {}
    for r in style:
        if r.get("source") != "da":
            continue
        (a, b), = r["mask_spans"]
        head = render(r)[a:b]
        reasoning = assistant(r)["reasoning_content"]
        assert reasoning.startswith(head) and head.endswith("\n\n") and reasoning[len(head):].startswith("2.  **"), head[-80:]
        assert key(r) not in by_key
        by_key[key(r)] = {"reasoning": reasoning, "head": head, "reply": assistant(r)["content"], "row": r}

    def convert(r: dict, hit: dict, n, rec: dict) -> dict | None:
        new = {"messages": json.loads(json.dumps(r["messages"])), "source": "da"}
        a = assistant(new)
        assert a["content"] == hit["reply"], f"row {n}: the reply differs from the style mix's"
        a["reasoning_content"] = hit["reasoning"]
        text = render(new)
        assert text.count(hit["reasoning"]) == 1, f"row {n}: the reasoning is not unique in the rendered text"
        start = text.index(hit["reasoning"])
        new["mask_spans"] = [[start, start + len(hit["head"])]]
        enc = build_labels(text, tok, MAX_SEQ_LEN, profile, mask_spans=new["mask_spans"])
        if len(enc["input_ids"]) >= MAX_SEQ_LEN:
            rec["dropped"] = f"{len(enc['input_ids'])} tokens >= {MAX_SEQ_LEN}"
            return None
        ids, labels = enc["input_ids"], enc["labels"]
        sup = tok.decode([i for i, l in zip(ids, labels) if l != -100])
        # Nothing of the head is supervised; supervision starts at step 2 and runs through the reply.
        assert sup.lstrip().startswith("2.  **") and "thinking process" not in sup, f"row {n}: supervised text starts {sup[:60]!r}"
        assert hit["reply"].strip()[-40:] in sup, f"row {n}: the reply is not supervised"
        plain = build_labels(text, tok, MAX_SEQ_LEN, profile)["labels"]
        n_masked = sum(1 for p, q in zip(plain, labels) if p != -100 and q == -100)
        assert all(not (p == -100 and q != -100) for p, q in zip(plain, labels)), f"row {n}: mask_spans added supervision"
        rec.update(masked_tokens=n_masked, new_supervised=supervised_tokens(tok, profile, new, MAX_SEQ_LEN),
                   old_reasoning_words=len(assistant(r)["reasoning_content"].split()), new_reasoning_words=len(hit["reasoning"].split()),
                   masked_words=len(hit["head"].split()), rendering_identical=(render(hit["row"]) == text))
        return new

    out, prov, used = [], [], set()
    for n, r in enumerate(mix):
        if r.get("source") != "da":
            out.append(r)                                   # byte-identical, in place
            continue
        k = key(r)
        rec = {"n": n, "id": "da_" + hashlib.sha256(k[1].encode()).hexdigest()[:10], "topup": False, "dropped": None,
               "old_supervised": supervised_tokens(tok, profile, r, MAX_SEQ_LEN)}
        hit = by_key.get(k)
        if hit is None:
            rec["dropped"] = "no match in the style mix"
            rec["user_head"] = k[1][:160]
            prov.append(rec)
            continue
        used.add(k)
        new = convert(r, hit, n, rec)
        prov.append(rec)
        if new is not None:
            out.append(new)
    # The style mix's DA rows that are not in the noagent mix: its pool-C top-ups, appended in its order.
    topups = [r for r in style if r.get("source") == "da" and key(r) not in used]
    for i, r in enumerate(topups):
        hit = by_key[key(r)]
        rec = {"n": 100000 + i, "id": "topup_" + hashlib.sha256(key(r)[1].encode()).hexdigest()[:10], "topup": True, "dropped": None}
        src_row = {"messages": r["messages"], "source": "da"}
        rec["old_supervised"] = supervised_tokens(tok, profile, src_row, MAX_SEQ_LEN)
        new = convert(r, hit, rec["n"], rec)
        prov.append(rec)
        if new is not None:
            out.append(new)

    od = Path("data/mixes") / name
    od.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(to_wire(r), ensure_ascii=False) + "\n" for r in out)
    (od / "mixture.jsonl").write_text(body, encoding="utf-8")
    with (od / "provenance.jsonl").open("w", encoding="utf-8") as f:
        for rec in prov:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    texts = [render(r) for r in out]
    census = gate_generation_boundary(texts, tok, MAX_SEQ_LEN, profile, bool(profile.thinking))
    kept = [p for p in prov if not p["dropped"]]
    sup_other = sum(supervised_tokens(tok, profile, r, MAX_SEQ_LEN) for r in out if r.get("source") != "da")
    sup_da_new = sum(p["new_supervised"] for p in kept)
    sup_da_old = sum(p["old_supervised"] for p in prov if not p["topup"] and not p["dropped"])
    total = sup_other + sup_da_new
    stats = {"name": name,
             "source": {"repo": SRC_REPO, "revision": src_sha, "rows": len(mix), "da_rows": sum(r.get("source") == "da" for r in mix)},
             "style": {"repo": STYLE_REPO, "revision": style_sha, "da_rows": len(by_key)},
             "rows": len(out), "da_rows": len(kept), "topup_rows": sum(p["topup"] for p in kept),
             "dropped": [{k_: v for k_, v in p.items() if k_ in ("n", "id", "dropped", "user_head")} for p in prov if p["dropped"]],
             "rendering_identical_to_style_row": sum(p.get("rendering_identical", False) for p in kept),
             "supervised_tokens": {"total": total, "da": sup_da_new, "da_in_source": sup_da_old, "other": sup_other,
                                   "masked_in_da_rows": sum(p["masked_tokens"] for p in kept)},
             "realised_da_pct": round(100 * sup_da_new / total, 2),
             "source_da_pct": round(100 * sup_da_old / (sup_other + sup_da_old), 2),
             "median_reasoning_words": {"source_da": statistics.median(p["old_reasoning_words"] for p in kept),
                                        "new_da": statistics.median(p["new_reasoning_words"] for p in kept),
                                        "masked_head": statistics.median(p["masked_words"] for p in kept)},
             "mask_gate": "passed", "census": {k_: v for k_, v in census.items() if not isinstance(v, (list, dict))},
             "max_seq_len": MAX_SEQ_LEN, "sha256": hashlib.sha256(body.encode()).hexdigest(),
             "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()}
    (od / "build_meta.json").write_text(json.dumps(stats, indent=1, default=str), encoding="utf-8")
    print(json.dumps(stats, indent=1, default=str))


def push(date: str, private: bool = False) -> None:
    from src.infra.huggingface import hf_repo_id, push_files, training_data_tags
    from src.naming import mix_name
    name = mix_name(STEM, PCT, date=date, suffix=SUFFIX)
    od = Path("data/mixes") / name
    meta = json.loads((od / "build_meta.json").read_text())
    src, sty, mrw = meta["source"], meta["style"], meta["median_reasoning_words"]
    fields = {
        "experiment": (
            "difficult-advice arm in base Qwen3.6's own reasoning layout on the 2026-12-10 plain-noagent base (no agentic rows, "
            "written system prompts kept). Each DA row's reasoning is base Qwen3.6's own opener and step 1 on that prompt (MASKED "
            "through the row's `mask_spans`, character offsets into the rendered text, so the model is conditioned on it and never "
            "trained to produce it) followed by its DA paragraphs converted one-per-step into numbered bold-headed steps with '-' "
            f"bullets (SUPERVISED). Nothing was generated for this mix: the reasoning is taken row for row from {sty['repo']} @ "
            f"{sty['revision'][:12]} (keyed by system + user prompt; mask_spans recomputed on the new rendering and checked against "
            f"the labels the run builds). An edit of {src['repo']} @ {src['revision'][:12]}: every non-DA row is byte-identical and "
            f"in place; each DA row keeps its system prompt, user message and reply and only its reasoning changes. "
            f"{meta['da_rows'] - meta['topup_rows']} of {src['da_rows']} source DA rows kept (dropped: {meta['dropped']}), plus the "
            f"style mix's {meta['topup_rows']} pool-C top-up rows appended (so the DA row set is the 11-30 style arm's); DA share "
            f"{meta['source_da_pct']}% -> {meta['realised_da_pct']}% of supervised tokens after masking; median DA reasoning "
            f"{mrw['source_da']} -> {mrw['new_da']} words, of which {mrw['masked_head']} masked; "
            f"{meta['supervised_tokens']['masked_in_da_rows']} tokens masked in all."),
        "date_generated": date,
        "constitution": CONSTITUTION,
        "source_repo": f"https://github.com/Matthew-Bozoukov/Lessons_from_constituitional_AFT.git @ {meta['git_sha']}",
        "models": (f"none generated here. The reasoning's step 1 is qwen/qwen3.6-27b via OpenRouter and steps 2+ are openai/gpt-6.1-terra "
                   f"via OpenRouter, both as published in {sty['repo']} @ {sty['revision']} (scratch/base_style_da/full_run.py). "
                   f"Base rows: {src['repo']} @ {src['revision']}."),
        "generation_config": json.dumps({"source": {"repo": src["repo"], "revision": src["revision"]},
                                         "reasoning_from": {"repo": sty["repo"], "revision": sty["revision"], "key": "system + user prompt"},
                                         "max_seq_len": meta["max_seq_len"], "mask_gate": meta["mask_gate"],
                                         "masked_tokens": meta["supervised_tokens"]["masked_in_da_rows"]}),
        "schema": ("mixture.jsonl: {messages: [{role, content, reasoning_content?}], source, mask_spans?} as the source mix plus mask_spans "
                   "on DA rows; provenance.jsonl: one record per DA row (mix index n or 100000+ for a top-up, token counts, dropped reason); "
                   "build_meta.json: totals"),
        "provenance": (f"uv run python -m scratch.base_style_da.noagent assemble --date {date} && "
                       f"uv run python -m scratch.base_style_da.noagent push --date {date}"),
    }
    fm = {"configs": [{"config_name": "default", "data_files": "mixture.jsonl"}],
          "tags": training_data_tags("mixture", STEM, CONSTITUTION, extra=("stage:final",))}
    print(push_files([od / "mixture.jsonl", od / "provenance.jsonl", od / "build_meta.json"], hf_repo_id(name), fields,
                     private=private, front_matter=fm))


if __name__ == "__main__":
    fire.Fire({"assemble": assemble, "push": push})
