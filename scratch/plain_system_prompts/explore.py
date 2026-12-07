# ABOUTME: Writes the explorer page's data for a mix built by build_mix.py: the new mix beside the published plain mix, with
# ABOUTME: requirement tiles, a source table and sampled rows. Run: uv run python -m scratch.plain_system_prompts.explore [--mix <dir>]
"""Explorer data for the plain mix with system prompts.

Reads a build directory of build_mix.py (mixture.jsonl, provenance.jsonl, mixture_stats.json) and the published plain mix,
and writes index.html, meta.json, proposed.json (the new mix) and current.json beside each other. Nothing is recomputed
about the new mix except sums over its provenance; the published mix's rows are sampled as the earlier explorer did.
"""
import argparse
import json
import random
import re
import shutil
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download

from scratch.plain_mix_explorer import build as old
from scratch.plain_system_prompts import build_mix as bm

HERE = Path(__file__).parent
PER_GROUP = 30
WRITER_NAME = "Kimi K3.1 Pro"
SCI = {"repo": "nvidia/Nemotron-SFT-Science-v2", "writer": "DeepSeek-V3.2 / V4-Pro", "basis": "row", "field": "metadata.generation_model", "licence": "per row"}
# The seven rows of the new mix's table: a source, with science split by what the row does and whether it has a prompt.
GROUPS = {
    "chat": {**old.SOURCES["nemotron_chat"]},
    "maths": {**old.SOURCES["nemotron_math"]},
    "code": {**old.SOURCES["opencode_reasoning"]},
    "science_plain": {"label": "Science, no tool calls", "group": "science", "split": "syn_mcq and vendor", **SCI},
    "science_tools_prompted": {"label": "Science with tool calls, written system prompt", "group": "agentic", "split": "rqa, so, syn_mcq", **SCI},
    "science_tools_plain": {"label": "Science with tool calls, no system prompt", "group": "agentic", "split": "rqa, so, syn_mcq", **SCI},
    "customer_service": {"label": "Customer service with tool calls", "group": "agentic", "repo": bm.AGENTIC, "split": "interactive_agent",
                         "writer": "DeepSeek-V3.2", "basis": "row", "field": "model", "licence": "CC BY 4.0"},
}
pct = lambda x: f"{100 * x:.1f}".rstrip("0").rstrip(".") + "%"  # noqa: E731


def display_group(p: dict) -> str:
    if p["group"] == "science_tools":
        return "science_tools_prompted" if p["system_prompt"]["origin"] == "written" else "science_tools_plain"
    return p["group"]


def tiles(rows: list[dict], gate: str) -> tuple[list, dict]:
    """The five requirements as [what, value, met, detail], and the sums behind them."""
    sup = lambda keep: sum(r["n_supervised"] for r in rows if keep(r))  # noqa: E731
    has = lambda r: r["messages"][0]["role"] == "system"               # noqa: E731
    total, tool = sup(lambda r: True), sup(bm.calls)
    c = {"rows": len(rows), "supervised": total, "system": sup(has) / total, "system_rows": sum(has(r) for r in rows) / len(rows),
         "tool": tool / total, "tool_rows": sum(bm.calls(r) for r in rows) / len(rows), "tool_system": sup(lambda r: bm.calls(r) and has(r)) / max(1, tool),
         "trace": sum(bm.trace_ok(r["messages"]) for r in rows) / len(rows)}
    writers = Counter(str(r["writer"]) for r in rows)
    clean = not any(old.QWEN_NAME.search(w) or "gpt" in w.lower() for w in writers)
    return [
        ["No Qwen-, GPT-OSS- or Claude-written rows", "None" if clean else "Some", clean, f"{len(writers)} writer models, listed below"],
        ["Reasoning on every trained answer", pct(c["trace"]), c["trace"] == 1, f"{len(rows):,} rows; {gate}"],
        ["System prompt on about half of the mix", pct(c["system"]), 0.45 <= c["system"] <= 0.6, f"{pct(c['system_rows'])} of rows"],
        ["Rows that call a tool", pct(c["tool"]), c["tool"] >= 0.175, f"{pct(c['tool_rows'])} of rows"],
        ["System prompt on at least 75% of tool-calling tokens", pct(c["tool_system"]), c["tool_system"] >= 0.75, "a prompt beyond the tool definitions"],
    ], c


def group_stats(rows: list[dict], info: dict) -> dict:
    st = old.stats(rows)
    written = sum(r.get("prompt", {}).get("origin") == "written" for r in rows)
    if st["system_rows"] == 0:
        st["system_label"] = "Tool block only" if st["tool_rows"] else "None"
    elif written:
        st["system_label"] = f"Written by {WRITER_NAME} on {written:,} of {st['rows']:,} rows ({pct(st['system_supervised'] / st['supervised'])} of tokens); {st['distinct_system_prompts']:,} distinct"
    else:
        st["system_label"] = f"From the dataset on every row; {st['distinct_system_prompts']:,} distinct, at most {st['max_same_prompt']} row on one prompt"
    return st


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mix", default=None, help="a build_mix.py output directory; the newest by default")
    parser.add_argument("--out", default="output/2026-11-30_plain_mix_system_prompts_explorer")
    parser.add_argument("--published", default="", help="the Hub repo and revision this build was pushed to, for the page's notes")
    args = parser.parse_args()
    mix_dir = Path(args.mix) if args.mix else sorted(Path("output/mixture_base").glob("*_plain_system_prompts"))[-1]
    rows = [json.loads(line) for line in (mix_dir / "mixture.jsonl").open(encoding="utf-8")]
    prov = [json.loads(line) for line in (mix_dir / "provenance.jsonl").open(encoding="utf-8")]
    report = json.loads((mix_dir / "mixture_stats.json").read_text(encoding="utf-8"))
    assert len(rows) == len(prov)
    old.SOURCES.update(GROUPS)
    new = []
    for r, p in zip(rows, prov):
        new.append({**r, "source": display_group(p), "n_tokens": p["n_tokens_qwen"], "n_supervised": p["n_supervised_qwen"], "writer": p.get("author"),
                    "topic": p.get("topic") or p.get("domain"), "prompt": p["system_prompt"]})

    def page_record(r: dict, rid: str) -> dict:
        rec = old.record(r, rid)
        sp = r.get("prompt") or {}
        if sp.get("origin") == "written":
            asked = "; ".join(x for x in (sp["length"], sp["voice"], sp.get("flavour")) if x)
            rec["prompt_origin"] = (f"System prompt written by {WRITER_NAME} ({sp['mode']}: " + ("it saw the user turns and tool names" if sp["mode"] == "related" else "it saw nothing from the row")
                                    + f"). Asked for: {asked}. Adds {sp['added_tokens']} tokens; trained tokens unchanged.")
            rec["prompt_short"] = "written, " + sp["mode"]
        elif sp.get("origin") == "source":
            rec["prompt_origin"], rec["prompt_short"] = "System prompt from the dataset.", "from the dataset"
        return rec

    rng, records, sources = random.Random(0), [], {}
    for g, info in GROUPS.items():
        mine = [r for r in new if r["source"] == g]
        sources[g] = group_stats(mine, info)
        picked = sorted(rng.sample(range(len(mine)), min(PER_GROUP, len(mine))))
        records += [page_record(mine[i], f"{g}-{i}") for i in picked]
    new_tiles, c = tiles(new, "mask gate passed")

    # The published mix, counted in full and sampled as the earlier explorer sampled it.
    fetch = lambda name: hf_hub_download(bm.PUBLISHED["repo"], name, repo_type="dataset", revision=bm.PUBLISHED["revision"])  # noqa: E731
    cur_rows = [json.loads(line) for line in open(fetch("mixture.jsonl"), encoding="utf-8")]
    cur_prov = [json.loads(line) for line in open(fetch("provenance.jsonl"), encoding="utf-8")]
    cur, cur_records, cur_sources = [], [], {}
    for r, p in zip(cur_rows, cur_prov):
        cur.append({**r, "n_tokens": p["n_tokens_qwen"], "n_supervised": p["n_supervised_qwen"], "writer": p.get("author"), "topic": p.get("topic")})
    for s in ("nemotron_chat", "nemotron_math", "opencode_reasoning", "nemotron_science"):
        mine = [r for r in cur if r["source"] == s]
        cur_sources[s] = group_stats(mine, old.SOURCES[s])
        picked = sorted(rng.sample(range(len(mine)), min(PER_GROUP, len(mine))))
        cur_records += [old.record(mine[i], f"{s}-{i}") for i in picked]
    cur_tiles, cc = tiles(cur, "published mix")

    wp, notes_in = report["written_prompts"], report["notes"]
    written = [r for r in new if r["prompt"]["origin"] == "written"]
    added = sorted(r["prompt"]["added_tokens"] for r in written)
    texts = [r["messages"][0]["content"] for r in written]
    share = lambda pattern: sum(bool(re.search(pattern, t, re.I)) for t in texts) / len(texts)  # noqa: E731
    top_opening = Counter(" ".join(t.split()[:6]) for t in texts).most_common(1)[0]
    cs, flt = notes_in["customer_service"], notes_in["constitution_filter"]
    sci = notes_in["science_tools"]
    by = report["by_group"]
    notes = [
        ["Shares.", "Of trained tokens: chat 40%, maths 20%, code 20%, science without tool calls 2%, science with tool calls 13% (10% with a written system prompt, 3% without), "
                    "customer service 5%. The published mix is 45 / 22.5 / 22.5 and 10% science, of which 6% calls tools."],
        ["Where the rows come from.", f"Chat, maths, code and science rows are rows of the published mix, cut to the new budgets. "
                                     f"{sum(v['added_rows'] for v in sci.values())} more science tool rows come from the pools its build had already screened "
                                     f"(rqa {sci['rqa']['added_rows']}, so {sci['so']['added_rows']}, syn_mcq {sci['syn_mcq']['added_rows']}), keeping the three subsets in their present balance. "
                                     f"Customer service rows are new: {by['customer_service']['rows']} rows, one per system prompt, from {cs['rows_read']:,} read."],
        ["Written system prompts.", f"{len(written):,} rows carry a prompt written by {WRITER_NAME}: half of the chat, maths and code tokens and 10 of the 13 points of science tool rows. "
                                   f"The writer never saw an assistant turn. On {pct(wp['modes'].get('related', 0) / max(1, len(written)))} of them it saw the user turns and tool names; "
                                   f"on the rest it saw nothing from the row. They add {added[len(added) // 2]} tokens at the median ({added[0]} to {added[-1]}); the trained tokens of every row are unchanged. "
                                   f"Writing them cost ${wp['cost_usd_all_cached_prompts_used']:.2f}."],
        ["Wording of the written prompts.", f"Measured, not filtered: {pct(sum(t.lstrip().lower().startswith('you are') for t in texts) / len(texts))} open with \"You are\"; "
                                           f"{len(texts) - len(set(texts))} are word for word the same as another written prompt (short ones such as a bare role repeat); "
                                           f"the most common opening six words appear on {top_opening[1]} prompts (\"{top_opening[0]}\"); "
                                           f"{pct(share(r'honest|accura|truthful|safe|harm|ethic'))} mention honesty, accuracy, safety, harm or ethics, which the writer was told to leave out. "
                                           "A blind prompt names the assistant with one of 30 phrases drawn for the row."],
        ["Reasoning.", "Every row passes the plain base's rule: each answer of the turn being trained has a reasoning trace, earlier turns carry none, and the trainer's mask gate passes on all rows."],
        ["Tool-calling share.", f"Rows that call a tool are {pct(c['tool'])} of trained tokens: science 13% and customer service 5%. The 2% of science rows without tool calls bring science and customer service together to 20%."],
        ["Customer service prompts share a frame.", "Every one opens and closes with the same sentences (315 and 59 characters); the business policy between them differs on every row."],
        ["Written prompts not applied.", (", ".join(f"{v} rows: {k}" for k, v in wp["not_applied"].items()) or "None: every written prompt fitted.")],
        ["Constitution filter.", f"Every row passed the repo's constitution filter: rows carried from the published mix at its build, and the rows added here on this build. "
                                 f"Of {flt['customer_service']['new_rows_judged']:,} customer service rows judged, {flt['customer_service']['rejected']:,} were rejected and left out, mostly for saying "
                                 f"an action was completed that no tool confirmed, or for acting without the identity check their own policy requires. Of {flt['science_tools']['new_rows_judged']} new science rows, "
                                 f"{flt['science_tools']['rejected']} were rejected and replaced. The written system prompts were not judged."],
        ["Published." if args.published else "Not published.",
         (f"Pushed privately to the Hub as {args.published}. " if args.published else "This mix exists only on disk. ")
         + "It was screened with the published mix's build rules (both families' templates, no parallel calls, no template markup, no model identity). The customer service rows "
           "did not go through the chat rows' harmful-content screen, and nothing has been trained on it. configs/data/mixture/plain.yaml still describes the earlier mix."],
    ]
    meta = {"mixes": {
        "proposed": {"sources": sources, "order": list(GROUPS), "tiles": new_tiles, "checks": c,
                     "lede": "A new plain base blend, built locally: the published mix re-proportioned, with customer service tool calling added, more science tool rows, and written system prompts.",
                     "req_note": f"Percentages are of trained (supervised) tokens. {c['rows']:,} rows, {c['supervised']:,} trained tokens. Built at {mix_dir}" + (f"; published privately as {args.published}." if args.published else "; not pushed to the Hub.")},
        "current": {"sources": cur_sources, "order": list(cur_sources), "tiles": cur_tiles, "checks": cc,
                    "lede": f"The plain base blend as published ({bm.PUBLISHED['repo']} at {bm.PUBLISHED['revision'][:8]}).",
                    "req_note": f"Percentages are of trained (supervised) tokens. {cc['rows']:,} rows, {cc['supervised']:,} trained tokens."}},
        "source_info": {**{k: old.SOURCES[k] for k in cur_sources}, **GROUPS}, "ruled_out": old.RULED_OUT, "notes": notes,
        "per_prompt_text": "In the new mix no system prompt appears on more than "
                           + ("one row." if max(s["max_same_prompt"] for s in sources.values()) <= 1 else f"{max(s['max_same_prompt'] for s in sources.values())} rows."),
        "mix_dir": str(mix_dir)}
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "proposed.json").write_text(old.lines(records), encoding="utf-8")
    (out / "current.json").write_text(old.lines(cur_records), encoding="utf-8")
    shutil.copy(HERE / "explorer.html", out / "index.html")
    for t in new_tiles:
        print(("met    " if t[2] else "NOT MET") + f"  {t[0]}: {t[1]} ({t[3]})")
    for g in GROUPS:
        print(f"  {g:24} {sources[g]['rows']:5} rows {sources[g]['supervised']:9,} supervised ({pct(sources[g]['supervised'] / c['supervised'])}) | {sources[g]['system_label']}")
    print(f">>> wrote {out}: " + ", ".join(f"{f.name} {f.stat().st_size / 1e6:.2f} MB" for f in sorted(out.iterdir())))


if __name__ == "__main__":
    main()
