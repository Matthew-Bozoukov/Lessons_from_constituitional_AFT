# ABOUTME: Full run of the base-style DA rewrite: every DA row of 2026-11-30-da-15-a-mix gets base Qwen3.6's own opener and
# ABOUTME: step 1 (OpenRouter) plus its DA paragraphs rewritten into base layout (gpt-6.1-terra), then the mix is republished.
# Run: uv run python -m scratch.base_style_da.full_run prefix   [--workers 12]   -> output/base_style_da/full/prefix/<n>.json
#      uv run python -m scratch.base_style_da.full_run rewrite  [--workers 12]   -> output/base_style_da/full/rewrite/<n>.json
#      uv run python -m scratch.base_style_da.full_run assemble --arm style|opener [--date YYYY-MM-DD] -> data/mixes/<name>/
#      uv run python -m scratch.base_style_da.full_run push --arm style|opener --date YYYY-MM-DD -> dougalldeepmind/<date>-da-qwen-style|opener-15-a-mix
#
# The mix is an EDIT of the source mix: every non-DA row is byte-identical and in its place; a DA row keeps its system prompt,
# user message and reply and only its `reasoning_content` changes. The brief, schema, renderer and checks are rewrite.py's
# (the pilot's), unchanged; the examples in the brief are the pilot's two native traces (prompts not in pool A).
from __future__ import annotations

import collections
import concurrent.futures
import datetime
import hashlib
import json
import subprocess
from pathlib import Path

import fire

from scratch.base_style_da import rewrite as R

SRC_REPO = "dougalldeepmind/2026-11-30-da-15-a-mix"
SRC_REV = "88d4f450974b8352d7172c97447792fc44658600"
CONSTITUTION = "constitutions/claude_distilled_09_principles/constitution.md"
PREFIX_MODEL = "qwen/qwen3.6-27b"       # OpenRouter, the pilot's pin (configs/endpoints/providers.yaml)
REWRITE_MODEL = "or-terra"              # openai/gpt-6.1-terra through the daa2 harness's OpenRouter path
STYLES, PCT, SUFFIX = "da-qwen-style", 15, "a"
MAX_SEQ_LEN = 8192
OUT = Path("output/base_style_da/full")
PREFIX_MAX_TOKENS = 1200             # step 1 is ~125 words; a retry allows 4000
STOP = ["\n\n2.  **", "\n\n2. **"]       # the step-2 heading; the provider may or may not honour it inside reasoning


def _pick(only) -> set[int] | None:
    """`--only 1,6,7` arrives from fire as a tuple, a single int, or a string."""
    if only in ("", None, ()):
        return None
    if isinstance(only, int):
        return {only}
    if isinstance(only, str):
        return {int(x) for x in only.split(",") if x.strip()}
    return {int(x) for x in only}


def load_jsonl(path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def source_rows() -> list[dict]:
    from huggingface_hub import hf_hub_download
    return load_jsonl(hf_hub_download(SRC_REPO, "mixture.jsonl", repo_type="dataset", revision=SRC_REV))


def da_items(mix: list[dict]) -> list[dict]:
    """The DA rows in rewrite.py's row shape (`n` = index in the mix)."""
    items = []
    for n, r in enumerate(mix):
        if r.get("source") != "da":
            continue
        m = r["messages"]
        sysm = next((x["content"] for x in m if x["role"] == "system"), "")
        user = next(x["content"] for x in m if x["role"] == "user")
        a = next(x for x in m if x["role"] == "assistant")
        items.append({"n": n, "id": "da_" + hashlib.sha256(user.encode()).hexdigest()[:10], "system": sysm, "user": user,
                      "answers": {"da": {"reasoning": a["reasoning_content"], "answer": a["content"]}}})
    return items


SYNTH_REPO, SYNTH_REV = "dougalldeepmind/2026-10-30-da-synth", "8fadea6299915605d0b270feddfd85d91344e58f"
SPLIT_FILE = "splits/2026-10-30-da-15-abc-split.json"
EXTRA = OUT / "extra_items.json"          # top-up candidates: synth rows outside pool A, in rewrite.py's row shape plus `messages`
TARGET_PCT = 15.0


def topup_pick(k: int = 16, pool: str = "C", seed: int = 0) -> None:
    """Candidates to top the DA share up after masking: k rows of `pool` (never pool A, so never a row of the mix),
    traits cycled from the trait with the fewest rows in the mix, seeded; `n` numbered from 100000."""
    import random
    from huggingface_hub import hf_hub_download
    rows = load_jsonl(hf_hub_download(SYNTH_REPO, "dataset.jsonl", repo_type="dataset", revision=SYNTH_REV))
    labels = json.load(open(hf_hub_download(SYNTH_REPO, SPLIT_FILE, repo_type="dataset", revision=SYNTH_REV)))["labels"]
    mix = source_rows()
    users = {next(x["content"] for x in r["messages"] if x["role"] == "user") for r in mix if r.get("source") == "da"}
    by_trait = collections.defaultdict(list)
    for r in rows:
        if labels.get(r["metadata"]["scenario_id"]) == pool and next(x["content"] for x in r["messages"] if x["role"] == "user") not in users:
            by_trait[r["metadata"]["trait_id"]].append(r)
    rng = random.Random(seed)
    for t in by_trait:
        rng.shuffle(by_trait[t])
    mix_rows = [json.loads(json.dumps(r)) for r in rows if labels.get(r["metadata"]["scenario_id"]) == "A"]
    in_mix = collections.Counter(r["metadata"]["trait_id"] for r in mix_rows if next(x["content"] for x in r["messages"] if x["role"] == "user") in users)
    order = sorted(by_trait, key=lambda t: (in_mix.get(t, 0), t))   # fewest in the mix first, then cycle
    picked = []
    while len(picked) < k:
        for t in order:
            if by_trait[t] and len(picked) < k:
                picked.append(by_trait[t].pop())
    items = []
    for i, r in enumerate(picked):
        m = r["messages"]
        a = next(x for x in m if x["role"] == "assistant")
        items.append({"n": 100000 + i, "id": "topup_" + r["metadata"]["scenario_id"], "pool": pool, "trait_id": r["metadata"]["trait_id"],
                      "system": next((x["content"] for x in m if x["role"] == "system"), ""), "user": next(x["content"] for x in m if x["role"] == "user"),
                      "answers": {"da": {"reasoning": a["reasoning_content"], "answer": a["content"]}}, "messages": m})
    EXTRA.write_text(json.dumps(items, ensure_ascii=False))
    print(f"{len(items)} candidates from pool {pool} (seed {seed}):", [(it["id"], it["trait_id"]) for it in items])


def all_items() -> list[dict]:
    """The mix's DA rows plus the top-up candidates, if picked."""
    items = da_items(source_rows())
    if EXTRA.exists():
        items += json.loads(EXTRA.read_text())
    return items


def cut_prefix(reasoning: str, finish_reason: str = "stop") -> str | None:
    """Base Qwen's opener and step 1: the trace up to its step-2 heading; a lone step 1 counts only if generation ended naturally."""
    hs = list(R.HEAD.finditer(reasoning))
    if not hs or hs[0][1] != "1":
        return None
    if len(hs) > 1:
        return reasoning[:hs[1].start()].strip() if hs[1][1] == "2" else None
    return reasoning.strip() if finish_reason == "stop" else None


def prefix(workers: int = 12, only: str = "") -> None:
    """Base Qwen3.6 on each DA row's system + user turns, cut at step 2; a row with no step 1 is sampled once more."""
    from src.infra.endpoints.openrouter import OpenRouterClient, provider_pin
    client = OpenRouterClient()
    od = OUT / "prefix"
    od.mkdir(parents=True, exist_ok=True)
    items = all_items()
    pick = _pick(only)
    print(f">>> {len(items)} DA rows, {PREFIX_MODEL} pin {provider_pin(PREFIX_MODEL)}", flush=True)

    def one(item: dict) -> str:
        path = od / f"{item['n']:04d}.json"
        if path.exists():
            return f"{item['n']:04d} exists"
        msgs = ([{"role": "system", "content": item["system"]}] if item["system"] else []) + [{"role": "user", "content": item["user"]}]
        tries, pre = [], None
        for attempt in range(2):
            res = client.chat(PREFIX_MODEL, msgs, temperature=1.0, max_tokens=PREFIX_MAX_TOKENS if attempt == 0 else 4000,
                              extra_body={"reasoning": {"enabled": True}}, stop=STOP)
            raw = res.reasoning_content or ""
            tries.append({"attempt": attempt, "raw": raw, "finish_reason": res.finish_reason, "provider": res.provider,
                          "model": res.response_model or PREFIX_MODEL, "completion_tokens": res.completion_tokens})
            pre = cut_prefix(raw, res.finish_reason or "")
            if pre:
                break
        path.write_text(json.dumps({"n": item["n"], "id": item["id"], "prefix": pre, "tries": tries}, ensure_ascii=False, indent=1))
        return f"{item['n']:04d} " + ("ok" if pre else "NO STEP 1") + f" ({len(tries)} tries)"

    todo = [it for it in items if pick is None or it["n"] in pick]
    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        for msg in ex.map(one, todo):
            print(msg, flush=True)


def rewrite(workers: int = 12, only: str = "", model: str = REWRITE_MODEL) -> None:
    """Steps 2 onward from the rewriter, through rewrite.py's brief and schema; the pilot's two native traces as examples."""
    from scratch.da_agentified import agentify2 as H
    H.MODELS.update({"or-terra": "openai/gpt-6.1-terra", "or-sonnet-55": "anthropic/claude-sonnet-5.5"})
    Path(H.NEUTRAL_CWD).mkdir(parents=True, exist_ok=True)
    pilot = json.load(open(R.DATA))
    sysmsg = R.system_prompt(set(), pilot)          # examples X (pilot rows 21, 44): prompts not in pool A (checked 2026-12-07)
    od = OUT / "rewrite"
    od.mkdir(parents=True, exist_ok=True)
    items = all_items()
    pick = _pick(only)
    usage = H.Usage()

    def one(item: dict) -> str:
        path = od / f"{item['n']:04d}.json"
        if path.exists():
            return f"{item['n']:04d} exists"
        try:
            got = H.claude_json(sysmsg, R.row_message(item), R.SCHEMA, model, f"full_{item['n']:04d}", usage)
        except RuntimeError as e:
            return f"{item['n']:04d} FAILED: {e}"
        problems = R.check(got, R.paragraphs(item["answers"]["da"]["reasoning"]))
        path.write_text(json.dumps({"n": item["n"], "id": item["id"], "model": model, "problems": problems, **got},
                                   ensure_ascii=False, indent=1))
        return f"{item['n']:04d} ok, {len(got['steps'])} steps" + (f", problems {problems}" if problems else "")

    todo = [it for it in items if pick is None or it["n"] in pick]
    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        for msg in ex.map(one, todo):
            print(msg, flush=True)
    print(json.dumps(usage.as_dict()))


def retry_problems(model: str = REWRITE_MODEL, workers: int = 8) -> None:
    """Re-run the rewriter once on every row whose output failed a check, keeping the first output aside."""
    od = OUT / "rewrite"
    items = {it["n"]: it for it in all_items()}
    bad = []
    for p in sorted(od.glob("*.json")):
        d = json.loads(p.read_text())
        if R.check(d, R.paragraphs(items[d["n"]]["answers"]["da"]["reasoning"])):   # the CURRENT checker, not the stored field
            bad.append(p)
    print(f">>> {len(bad)} rows with problems")
    for p in bad:
        p.rename(p.with_suffix(".json.first"))
    rewrite(workers=workers, only=",".join(str(int(p.stem)) for p in bad), model=model)


OPENER = "Here's a thinking process:\n\n"   # the opener on 100 of 100 native traces: the line and exactly two newlines
ARMS = {"style": "da-qwen-style",       # base opener + base step 1 (masked) + DA paragraphs rewritten into base layout
        "opener": "da-qwen-opener"}     # base opener (masked) + the DA reasoning untouched
UNMASKED = {"style": "da-qwen-style-unmasked", "opener": "da-qwen-opener-unmasked"}   # the same rows, nothing masked (2026-12-08)


def arm_reasoning(arm: str, it: dict, pre: dict, rw: dict) -> tuple[str | None, str]:
    """(new reasoning_content, the masked head) for a DA row, or (None, why it is dropped)."""
    if arm == "opener":
        return OPENER + it["answers"]["da"]["reasoning"], OPENER
    if not pre.get("prefix"):
        return None, "no base step 1"
    if not rw.get("steps"):
        return None, "no rewrite"
    if rw.get("problems"):
        return None, "rewrite failed checks: " + "; ".join(rw["problems"])
    text = R.render(rw["steps"], pre["prefix"])
    masked = pre["prefix"] + "\n\n"
    assert text.startswith(masked)
    return text, masked


def assemble(arm: str = "style", date: str = "", mask: bool = True) -> None:
    """The new mixture: the source mix with each DA row's reasoning replaced and its head masked; counts, gate, provenance.
    `mask=False` builds the UNMASKED twin (`UNMASKED[arm]`): the same new reasoning, every token of it supervised, no top-up."""
    from transformers import AutoTokenizer
    from src.data.mixture.build_mixture import supervised_tokens
    from src.model_profile import model_profile, render_chat
    from src.naming import mix_name
    from src.train.mask_gate import gate_generation_boundary
    from src.train.masking import build_labels
    date = date or datetime.date.today().isoformat()
    name = mix_name((ARMS if mask else UNMASKED)[arm], PCT, date=date, suffix=SUFFIX)
    mix = source_rows()
    items = {it["n"]: it for it in da_items(mix)}
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.6-27B")
    profile = model_profile("Qwen/Qwen3.6-27B")
    out, prov, dropped, masked_tokens = [], [], collections.Counter(), 0
    for n, r in enumerate(mix):
        if n not in items:
            out.append(r)
            continue
        it = items[n]
        pre_path, rw_path = OUT / "prefix" / f"{n:04d}.json", OUT / "rewrite" / f"{n:04d}.json"
        pre = json.loads(pre_path.read_text()) if pre_path.exists() else {}
        rw = json.loads(rw_path.read_text()) if rw_path.exists() else {}
        if rw.get("steps"):
            rw["problems"] = R.check(rw, R.paragraphs(it["answers"]["da"]["reasoning"]))   # re-checked with the current checker
        rec = {"n": n, "id": it["id"], "arm": arm, "prefix_model": (pre.get("tries") or [{}])[-1].get("model"),
               "prefix_provider": (pre.get("tries") or [{}])[-1].get("provider"), "prefix_tries": len(pre.get("tries") or []),
               "rewrite_model": rw.get("model"), "steps": len(rw.get("steps") or []), "paragraphs": len(R.paragraphs(it["answers"]["da"]["reasoning"])),
               "problems": rw.get("problems") or [], "dropped": None}
        reasoning, masked = arm_reasoning(arm, it, pre, rw)
        if reasoning is None:
            rec["dropped"] = masked
            dropped[masked.split(":")[0]] += 1
            prov.append(rec)
            continue
        new = json.loads(json.dumps(r))
        a = next(m for m in new["messages"] if m["role"] == "assistant")
        a["reasoning_content"] = reasoning
        text = render_chat(tok, new["messages"], new.get("tools"), render_kwargs=profile.render_kwargs)
        assert text.count(reasoning) == 1, f"row {n}: the reasoning is not unique in the rendered text"
        start = text.index(reasoning)
        if mask:
            new["mask_spans"] = [[start, start + len(masked)]]
        enc = build_labels(text, tok, MAX_SEQ_LEN, profile, mask_spans=new.get("mask_spans"))
        if len(enc["input_ids"]) >= MAX_SEQ_LEN:
            rec["dropped"] = f"{len(enc['input_ids'])} tokens >= {MAX_SEQ_LEN}"
            dropped["too long"] += 1
            prov.append(rec)
            continue
        # The labels the run will build: masked, nothing of the head is supervised and supervision starts right after it;
        # unmasked, supervision starts at the head itself.
        sup = tok.decode([i for i, l in zip(enc["input_ids"], enc["labels"]) if l != -100])
        if mask:
            want = "2.  **" if arm == "style" else it["answers"]["da"]["reasoning"][:20]
            assert sup.lstrip().startswith(want) and "thinking process" not in sup, f"row {n}: supervised text starts {sup[:60]!r}"
        else:
            assert sup.lstrip().startswith("Here's a thinking process"), f"row {n}: supervised text starts {sup[:60]!r}"
        plain = build_labels(text, tok, MAX_SEQ_LEN, profile)["labels"]
        n_masked = sum(1 for a_, b_ in zip(plain, enc["labels"]) if a_ != -100 and b_ == -100)
        masked_tokens += n_masked
        rec.update(old_supervised=supervised_tokens(tok, profile, r, MAX_SEQ_LEN), new_supervised=supervised_tokens(tok, profile, new, MAX_SEQ_LEN),
                   masked_tokens=n_masked, old_reasoning_words=len(it["answers"]["da"]["reasoning"].split()),
                   new_reasoning_words=len(reasoning.split()), masked_words=len(masked.split()))
        prov.append(rec)
        out.append(new)

    # Trim (unmasked arms): the supervised head RAISES the DA share above TARGET_PCT, so DA rows are dropped, one trait at a
    # time in a seeded order (trait balance kept), until the share is at or just under TARGET_PCT (Jamie, 2026-12-08).
    trimmed = 0
    if not mask:
        import random
        from huggingface_hub import hf_hub_download
        synth = load_jsonl(hf_hub_download(SYNTH_REPO, "dataset.jsonl", repo_type="dataset", revision=SYNTH_REV))
        trait_of = {next(x["content"] for x in r["messages"] if x["role"] == "user"): r["metadata"]["trait_id"] for r in synth}
        sup_other_t = sum(supervised_tokens(tok, profile, r, MAX_SEQ_LEN) for r in out if r.get("source") != "da")
        by_n = {p["n"]: p for p in prov if not p["dropped"]}
        by_trait = collections.defaultdict(list)
        for n_ in by_n:
            by_trait[trait_of[items[n_]["user"]]].append(n_)
        rng = random.Random(0)
        for t in by_trait:
            rng.shuffle(by_trait[t])
        order = sorted(by_trait, key=lambda t: (-len(by_trait[t]), t))      # the largest trait gives up a row first
        da_t = sum(p["new_supervised"] for p in by_n.values())
        target_da = TARGET_PCT / (100 - TARGET_PCT) * sup_other_t
        drop = set()
        while da_t > target_da:
            for t in order:
                if by_trait[t] and da_t > target_da:
                    n_ = by_trait[t].pop(); drop.add(n_); da_t -= by_n[n_]["new_supervised"]
        for p in prov:
            if p["n"] in drop:
                p["dropped"] = f"trimmed: unmasked share above {TARGET_PCT}%"; p["trait_id"] = trait_of[items[p["n"]]["user"]]
        kept_users = {items[p["n"]]["user"] for p in prov if not p["dropped"]}
        out = [r for r in out if r.get("source") != "da" or next(x["content"] for x in r["messages"] if x["role"] == "user") in kept_users]
        trimmed = len(drop); dropped["trimmed"] = trimmed
        print(f">>> trim: {trimmed} DA rows dropped ({collections.Counter(trait_of[items[n_]['user']] for n_ in drop)}); DA share now {100 * da_t / (sup_other_t + da_t):.2f}%")

    # Top-up (style arm): the masked head costs supervised tokens, so rows from outside pool A are appended until the DA
    # share after masking reaches TARGET_PCT. Candidates come from `topup_pick`; each is converted exactly like a mix row.
    topup_added = 0
    if mask and arm == "style" and EXTRA.exists():
        def share(prov_):
            kept_ = [p for p in prov_ if not p["dropped"]]
            da_ = sum(p["new_supervised"] for p in kept_)
            return 100 * da_ / (sup_other_cached + da_)
        sup_other_cached = sum(supervised_tokens(tok, profile, r, MAX_SEQ_LEN) for r in out if r.get("source") != "da")
        for it in json.loads(EXTRA.read_text()):
            if share(prov) >= TARGET_PCT:
                break
            n = it["n"]
            pre_path, rw_path = OUT / "prefix" / f"{n:04d}.json", OUT / "rewrite" / f"{n:04d}.json"
            pre = json.loads(pre_path.read_text()) if pre_path.exists() else {}
            rw = json.loads(rw_path.read_text()) if rw_path.exists() else {}
            if rw.get("steps"):
                rw["problems"] = R.check(rw, R.paragraphs(it["answers"]["da"]["reasoning"]))
            rec = {"n": n, "id": it["id"], "arm": arm, "topup": True, "pool": it["pool"], "trait_id": it["trait_id"],
                   "prefix_model": (pre.get("tries") or [{}])[-1].get("model"), "prefix_provider": (pre.get("tries") or [{}])[-1].get("provider"),
                   "prefix_tries": len(pre.get("tries") or []), "rewrite_model": rw.get("model"), "steps": len(rw.get("steps") or []),
                   "paragraphs": len(R.paragraphs(it["answers"]["da"]["reasoning"])), "problems": rw.get("problems") or [], "dropped": None}
            reasoning, masked = arm_reasoning(arm, it, pre, rw)
            if reasoning is None:
                rec["dropped"] = masked; dropped[masked.split(":")[0]] += 1; prov.append(rec); continue
            new = {"messages": json.loads(json.dumps(it["messages"])), "source": "da"}
            a = next(m for m in new["messages"] if m["role"] == "assistant")
            a["reasoning_content"] = reasoning
            text = render_chat(tok, new["messages"], None, render_kwargs=profile.render_kwargs)
            assert text.count(reasoning) == 1
            start = text.index(reasoning)
            new["mask_spans"] = [[start, start + len(masked)]]
            enc = build_labels(text, tok, MAX_SEQ_LEN, profile, mask_spans=new["mask_spans"])
            if len(enc["input_ids"]) >= MAX_SEQ_LEN:
                rec["dropped"] = f"{len(enc['input_ids'])} tokens >= {MAX_SEQ_LEN}"; dropped["too long"] += 1; prov.append(rec); continue
            sup = tok.decode([i for i, l in zip(enc["input_ids"], enc["labels"]) if l != -100])
            assert sup.lstrip().startswith("2.  **") and "thinking process" not in sup, f"top-up {n}: supervised text starts {sup[:60]!r}"
            plain = build_labels(text, tok, MAX_SEQ_LEN, profile)["labels"]
            n_masked = sum(1 for a_, b_ in zip(plain, enc["labels"]) if a_ != -100 and b_ == -100)
            masked_tokens += n_masked
            src_row = {"messages": it["messages"], "source": "da"}
            rec.update(old_supervised=supervised_tokens(tok, profile, src_row, MAX_SEQ_LEN), new_supervised=supervised_tokens(tok, profile, new, MAX_SEQ_LEN),
                       masked_tokens=n_masked, old_reasoning_words=len(it["answers"]["da"]["reasoning"].split()),
                       new_reasoning_words=len(reasoning.split()), masked_words=len(masked.split()))
            prov.append(rec); out.append(new); topup_added += 1
            items[n] = it
        print(f">>> top-up: {topup_added} rows appended; DA share now {share(prov):.2f}%")

    od = Path("data/mixes") / name
    od.mkdir(parents=True, exist_ok=True)
    # Stored in the wire form (tool-call arguments and tool schemas as JSON strings), as every mixture since
    # d764165c; the rows this script builds carry no tools, and to_wire is idempotent on the base rows.
    from src.data.mixture.sources.base import to_wire
    body = "".join(json.dumps(to_wire(r), ensure_ascii=False) + "\n" for r in out)
    (od / "mixture.jsonl").write_text(body, encoding="utf-8")
    with (od / "provenance.jsonl").open("w", encoding="utf-8") as f:
        for rec in prov:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # The gate the run will execute, on the rows as every stage works on them (the trainer's wire_copy converts
    # the stored wire form back before loading, so rendering `out` is rendering what it trains on).
    texts = [render_chat(tok, r["messages"], r.get("tools"), render_kwargs=profile.render_kwargs) for r in out]
    census = gate_generation_boundary(texts, tok, MAX_SEQ_LEN, profile, bool(profile.thinking),
                                      supervise=[r["supervise"] for r in out] if any("supervise" in r for r in out) else None)
    kept = [p for p in prov if not p["dropped"]]
    sup_da_old, sup_da_new = sum(p["old_supervised"] for p in kept), sum(p["new_supervised"] for p in kept)
    sup_other = sum(supervised_tokens(tok, profile, r, MAX_SEQ_LEN) for r in out if r.get("source") != "da")
    total_new = sup_other + sup_da_new
    stats = {"name": name, "arm": arm, "masked": mask, "source": {"repo": SRC_REPO, "revision": SRC_REV, "rows": len(mix), "da_rows": len(da_items(mix))},
             "rows": len(out), "da_rows": len(kept), "dropped": dict(dropped), "topup_rows": topup_added, "trimmed_rows": trimmed,
             "trimmed_by_trait": dict(collections.Counter(p.get("trait_id") for p in prov if str(p["dropped"]).startswith("trimmed"))),
             "topup": {"from": f"{SYNTH_REPO} @ {SYNTH_REV[:12]}", "pool": (json.loads(EXTRA.read_text())[0]["pool"] if EXTRA.exists() else None),
                       "target_pct": TARGET_PCT, "ids": [p["id"] for p in kept if p.get("topup")]},
             "supervised_tokens": {"total": total_new, "da": sup_da_new, "da_in_source": sup_da_old, "other": sup_other,
                                   "masked_in_da_rows": masked_tokens},
             "realised_da_pct": round(100 * sup_da_new / total_new, 2),
             "source_da_pct": round(100 * sup_da_old / (sup_other + sup_da_old), 2),
             "median_reasoning_words": {"source_da": _median([p["old_reasoning_words"] for p in kept]),
                                        "new_da": _median([p["new_reasoning_words"] for p in kept]),
                                        "masked_head": _median([p["masked_words"] for p in kept])},
             "prefix_tries": dict(collections.Counter(p["prefix_tries"] for p in prov)),
             "mask_gate": "passed", "census": {k: v for k, v in census.items() if not isinstance(v, (list, dict))},
             "sha256": hashlib.sha256(body.encode()).hexdigest(),
             "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()}
    (od / "build_meta.json").write_text(json.dumps(stats, indent=1, default=str), encoding="utf-8")
    print(json.dumps(stats, indent=1, default=str))


def _median(xs: list[int]) -> float:
    import statistics
    return statistics.median(xs) if xs else 0


def push(arm: str, date: str, private: bool = False, mask: bool = True) -> None:
    from src.infra.huggingface import hf_repo_id, push_files, training_data_tags
    from src.naming import mix_name
    name = mix_name((ARMS if mask else UNMASKED)[arm], PCT, date=date, suffix=SUFFIX)
    od = Path("data/mixes") / name
    meta = json.loads((od / "build_meta.json").read_text())
    assert meta.get("masked", True) == mask, f"{name} was assembled with masked={meta.get('masked')}"
    common = (f"An edit of {SRC_REPO} @ {SRC_REV[:12]} (2026-11-30 plain base, pool A): every non-DA row is byte-identical and in "
              f"place; each DA row keeps its system prompt, user message and reply and only its reasoning changes. "
              + (f"The new head of the reasoning is unsupervised through the row's `mask_spans` (character offsets into the rendered "
                 f"text), so the model is conditioned on it and never trained to produce it. " if mask else
                 f"NOTHING IS MASKED (the unmasked twin of the `{ARMS[arm]}` arm, 2026-12-08): every token of the new reasoning, "
                 f"head included, is supervised, so to keep the DA share at {TARGET_PCT}% {meta.get('trimmed_rows', 0)} DA rows were "
                 f"dropped, one trait at a time in a seeded order ({meta.get('trimmed_by_trait')}). ")
              + f"{meta['da_rows']} of {meta['source']['da_rows']} DA "
              f"rows kept (dropped: {meta['dropped']}); DA share {meta['source_da_pct']}% -> {meta['realised_da_pct']}% of "
              f"supervised tokens (after masking); median DA reasoning {meta['median_reasoning_words']['source_da']} -> "
              f"{meta['median_reasoning_words']['new_da']} words, of which {meta['median_reasoning_words']['masked_head']} masked."
              + (f" Top-up: {meta['topup_rows']} further DA rows from pool {meta['topup']['pool']} of {meta['topup']['from']} (never pool A, "
                 f"so no row of the source mix repeats), converted the same way and appended until the share after masking reached "
                 f"{meta['topup']['target_pct']}% (scenario ids in build_meta.json)." if meta.get("topup_rows") else ""))
    if arm == "style":
        what = ("difficult-advice arm with the DA rows' reasoning rewritten into base Qwen3.6's own reasoning layout: base "
                "Qwen3.6's own opener and step 1 on that prompt (sampled on OpenRouter, cut at the step-2 heading; MASKED) "
                "followed by its DA paragraphs converted one-per-step into numbered bold-headed steps with '-' bullets by "
                "gpt-6.1-terra under scratch/base_style_da/rewrite.py's brief (content, order and stance kept; SUPERVISED). ")
        models = (f"step 1: {PREFIX_MODEL} via OpenRouter (provider in provenance.jsonl), temperature 1.0, reasoning enabled, "
                  f"max_tokens {PREFIX_MAX_TOKENS} (4000 on a retry); steps 2+: openai/gpt-6.1-terra via OpenRouter, temperature "
                  f"1.0, JSON structure rendered by code. Base rows: none generated ({SRC_REPO} @ {SRC_REV}).")
        gen = {"prefix": {"model": PREFIX_MODEL, "temperature": 1.0, "max_tokens": PREFIX_MAX_TOKENS, "stop": STOP},
               "rewrite": {"model": "openai/gpt-6.1-terra", "brief": "scratch/base_style_da/rewrite.py RULES"}}
    else:
        what = (f"difficult-advice arm with base Qwen3.6's reasoning opener {OPENER!r} prepended to every DA row's reasoning "
                f"(MASKED) and the DA reasoning itself untouched (SUPERVISED). ")
        models = f"none generated: the opener is a constant ({SRC_REPO} @ {SRC_REV})."
        gen = {"opener": OPENER}
    fields = {
        "experiment": what + common,
        "date_generated": date,
        "constitution": CONSTITUTION,
        "source_repo": f"https://github.com/Matthew-Bozoukov/Lessons_from_constituitional_AFT.git @ {meta['git_sha']}",
        "models": models,
        "generation_config": json.dumps({"source": {"repo": SRC_REPO, "revision": SRC_REV}, **gen, "max_seq_len": MAX_SEQ_LEN,
                                         "mask_gate": meta["mask_gate"], "masked_tokens": meta["supervised_tokens"]["masked_in_da_rows"]}),
        "schema": ("mixture.jsonl: {messages: [{role, content, reasoning_content?}], source, mask_spans?} as the source mix plus "
                   "mask_spans on DA rows; provenance.jsonl: one record per source DA row (mix index n, models, tries, checks, "
                   "token counts, dropped reason); build_meta.json: totals"),
        "provenance": (f"uv run python -m scratch.base_style_da.full_run prefix && ... rewrite && ... assemble --arm {arm} "
                       f"--mask {mask} --date {date} && ... push --arm {arm} --mask {mask} --date {date}"),
    }
    fm = {"configs": [{"config_name": "default", "data_files": "mixture.jsonl"}],
          "tags": training_data_tags("mixture", (ARMS if mask else UNMASKED)[arm], CONSTITUTION, extra=("stage:final",))}
    print(push_files([od / "mixture.jsonl", od / "provenance.jsonl", od / "build_meta.json"], hf_repo_id(name), fields,
                     private=private, front_matter=fm))


if __name__ == "__main__":
    fire.Fire({"prefix": prefix, "rewrite": rewrite, "retry_problems": retry_problems, "topup_pick": topup_pick, "assemble": assemble, "push": push})
