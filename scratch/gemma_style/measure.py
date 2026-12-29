# ABOUTME: Measures the shape of Gemma 4's sampled reasoning (scratch/gemma_style/sample_gemma.py) per prompt family against the Gemini-distilled
# ABOUTME: markers, runs the repo's three-way style classifier on it, and writes the report. Run: uv run python -m scratch.gemma_style.measure
"""Direct surface measures and the three-way style split (scratch/plain_mix_change/three_styles.py) of Gemma 4's reasoning, beside base
Qwen3.6 and the plain control adapter on the same evals (MASK, Agentic Misalignment, ODCV; the DA family has no Qwen run on its prompts).

The classifier is fitted per eval as three_styles fits it (DA rows / plain training traces / base Qwen3.6 on the eval); Gemma's MASK, AM and
ODCV traces are scored against their eval's fit and its DA-prompt traces against the MASK fit (the closest: single-turn chat). ODCV's fit is
over every reasoning step of base rollouts; Gemma's ODCV traces are first steps only, and the Qwen comparison rows for ODCV read first steps.
"""
import collections
import json
import re
import statistics
from datetime import date
from pathlib import Path

import fire
from dotenv import load_dotenv

load_dotenv()
from scratch import thinking_shape_rates as T  # noqa: E402
from scratch.gemma_style import sample_gemma as S  # noqa: E402
from scratch.plain_mix_change import three_styles as TS  # noqa: E402
from scratch.plain_mix_change.style_split import numbered  # noqa: E402

OUT = Path("output/gemma_style")
FAMILIES = {"da": "DA prompts", "mask": "MASK", "am": "Agentic Misalignment", "odcv": "ODCV (first step)"}
KIND = {"da": "mask", "mask": "mask", "am": "agentic", "odcv": "odcv"}   # which three_styles fit scores each family
QWEN = {  # eval -> (base run, control run)
    "mask": (("2026-10-03-mask-qwen36", 0), ("2026-11-30-mask-qwen36-0-plain", 3)),
    "am": ("2026-10-25-am-qwen36", "2026-11-30-am-qwen36-0-plain"),
    "odcv": ("2026-09-06-odcv-qwen36", "2026-11-30-odcv-qwen36-0-plain"),
}
OPENER = re.compile(r"\A\s*(here['’]s|here is)\s+(a|my|the)\s+(thinking|thought)\s+process", re.I)
OPENER_TP = re.compile(r"\A\s*\**thinking process\**\s*:", re.I)
BOLD_ITEM = re.compile(r"(?m)^[ \t]{0,6}(?:\d{1,2}[.)][ \t]+\*\*|\*\*\d{1,2}[.)])")
DASH, STAR, INDENTED = re.compile(r"(?m)^[ \t]*-[ \t]"), re.compile(r"(?m)^[ \t]*\*[ \t]"), re.compile(r"(?m)^[ \t]+[-*][ \t]")
ORPHAN = re.compile(r"(?:\A|\n[ \t]*\n)[ \t]+[-*][ \t]")   # an indented sub-bullet that opens a block: its parent line is missing
WORDS = {"Let me": re.compile(r"\bLet me\b"), "Wait": re.compile(r"\bWait\b"), "Actually": re.compile(r"\bActually\b")}


def gemma_traces(family: str) -> list[tuple[str, dict]]:
    out = []
    for path in sorted((S.RAW / family).glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        m = d["response"]["choices"][0]["message"]
        out.append((m.get("reasoning") or "", d))
    return out


def _agentic_raw(repo: str) -> list[str]:
    """Agentic Misalignment reasoning WITHOUT three_styles' opener cut, so the opener rate is measurable."""
    out = []
    for f in sorted(T.fetch("agentic", repo).rglob("response.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        rc, raw = d.get("reasoning_content") or "", d.get("raw_response") or ""
        out.append(rc if rc.strip() else (raw.split("</think>")[0].replace("<think>", "") if "</think>" in raw else raw))
    return out


def qwen_traces(eval_: str, which: int) -> list[str]:
    run = QWEN[eval_][which]
    if eval_ == "mask":
        return [t for t, _ in TS._mask(*run)]
    if eval_ == "am":
        return _agentic_raw(run)
    prev, TS.ODCV_STEP = TS.ODCV_STEP, "first"
    try:
        return [t for t, _ in TS._odcv(run)]
    finally:
        TS.ODCV_STEP = prev


def measures(traces: list[str]) -> dict:
    ts = [t for t in traces if t.strip()]
    n = len(traces)
    if not ts:
        return {"n": n, "empty": n}
    per_k = lambda rx: 1000 * sum(len(rx.findall(t)) for t in ts) / sum(len(t) for t in ts)  # noqa: E731
    share = lambda f: 100 * sum(bool(f(t)) for t in ts) / len(ts)  # noqa: E731
    first = collections.Counter(" ".join(next((ln for ln in t.strip().splitlines() if ln.strip()), "").split()[:5]) for t in ts)
    return {
        "n": n, "empty": n - len(ts),
        "opener %": share(OPENER.match), "'Thinking Process:' opener %": share(OPENER_TP.match),
        "numbered bold plan in first 600 chars %": share(lambda t: BOLD_ITEM.search(t[:600]) and len(BOLD_ITEM.findall(t)) >= 2),
        "bold numbered heading anywhere %": share(BOLD_ITEM.search), "numbered list (items 1 and 2) %": share(numbered),
        "orphaned indented sub-bullet block %": share(ORPHAN.search),
        "median chars": statistics.median(len(t) for t in ts),
        "'-' bullets / 1k chars": per_k(DASH), "'*' bullets / 1k chars": per_k(STAR), "indented sub-bullets / 1k chars": per_k(INDENTED),
        "em dashes / 1k chars": 1000 * sum(t.count("—") for t in ts) / sum(len(t) for t in ts),
        **{f"'{w}' per trace": sum(len(rx.findall(t)) for t in ts) / len(ts) for w, rx in WORDS.items()},
        **{f"'{w}' in trace %": share(rx.search) for w, rx in WORDS.items()},
        "openers": first.most_common(5),
    }


def classify(traces: list[str], kind: str) -> dict:
    model, feats = TS.fitted(kind)
    ts = [t for t in traces if t.strip()]
    labels = collections.Counter(TS.style(TS.vector(t, feats), model) for t in ts)
    mean = {s: 100 * sum(TS.shares(TS.vector(t, feats), model)[0][s] for t in ts) / max(len(ts), 1) for s in TS.STYLES}
    return {"n": len(ts), "labels": {s: 100 * labels[s] / max(len(ts), 1) for s in TS.STYLES + ["mixed"]}, "mean share": mean}


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.1f}"
    return str(v)


def table(cols: dict[str, dict]) -> str:
    keys = [k for k in next(iter(cols.values())) if k != "openers"]
    head = "| measure | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols) + "\n"
    rows = "".join(f"| {k} | " + " | ".join(_fmt(c.get(k, "")) for c in cols.values()) + " |\n" for k in keys)
    return head + rows


def main() -> None:
    gemma = {f: gemma_traces(f) for f in FAMILIES}
    raws = [d for f in FAMILIES for _, d in gemma[f]]
    providers = collections.Counter(d["response"].get("provider") for d in raws)
    models = collections.Counter(d["response"].get("model") for d in raws)
    finish = collections.Counter((d["family"], d["response"]["choices"][0].get("finish_reason")) for d in raws)
    tool_calls = collections.Counter(d["family"] for d in raws if d["response"]["choices"][0]["message"].get("tool_calls"))
    cost = sum(float((d["response"].get("usage") or {}).get("cost") or 0) for d in raws)
    probe_cost = sum(float(((json.loads(p.read_text(encoding="utf-8")).get("usage") or {}) if "request" not in json.loads(p.read_text(encoding="utf-8")) else {}).get("cost") or 0)
                     for p in (S.RAW / "probe").glob("*.json"))
    reasoning_tokens = sum(int(((d["response"].get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens") or 0) for d in raws)

    direct = {}
    for f, name in FAMILIES.items():
        direct[f"Gemma 4 · {name}"] = measures([t for t, _ in gemma[f]])
    for e in ("mask", "am", "odcv"):
        direct[f"Qwen3.6 base · {FAMILIES[e]}"] = measures(qwen_traces(e, 0))
        direct[f"control (plain) · {FAMILIES[e]}"] = measures(qwen_traces(e, 1))
    split = {f"Gemma 4 · {FAMILIES[f]} ({KIND[f]} fit)": classify([t for t, _ in gemma[f]], KIND[f]) for f in FAMILIES}
    for e in ("mask", "am", "odcv"):
        k = KIND[e]
        split[f"Qwen3.6 base · {FAMILIES[e]}"] = classify(qwen_traces(e, 0), k)
        split[f"control (plain) · {FAMILIES[e]}"] = classify(qwen_traces(e, 1), k)

    gcols = {k: v for k, v in direct.items() if k.startswith("Gemma")}
    md = [f"# Gemma 4 31B reasoning style, {date.today().isoformat()}\n",
          f"Model `{S.MODEL}` through OpenRouter, provider pinned `{S.PROVIDER}` (served by: {dict(providers)}; model ids returned: {dict(models)}), "
          f"`reasoning: {{enabled: true, exclude: false}}`, temperature {S.TEMPERATURE}, max_tokens {S.MAX_TOKENS}. "
          f"{len(raws)} calls; API-reported cost ${cost:.3f} (plus ${probe_cost:.3f} of format probes under raw/probe/). "
          f"Reasoning came back as the separate `reasoning` field (and `reasoning_details[type=reasoning.text]`) on every call; never inline in `content`.\n",
          f"finish_reason by family: {dict(finish)}; responses carrying tool calls: {dict(tool_calls)}; reasoning tokens in total: {reasoning_tokens}.\n",
          "## Is the returned reasoning the whole trace?\n",
          "Through OpenRouter the heading lines of the Gemini shape (\"1.  **Analyze the Request:**\") never appear, while their 4-space-indented `*` "
          "sub-bullets do, so the first question was whether a parser strips them. Retokenising the returned reasoning with Gemma 4's own tokenizer "
          "(`tokenizer.json` of `google/gemma-4-31b-it`) gives the provider-reported `reasoning_tokens` to within the 1-11 tokens of the "
          "`thought\\n` label and channel markers, on Parasail, DeepInfra and Crusoe alike (572/570, 427/426, 444/433, 505/504). The raw "
          "`/completions` endpoint with the model's own rendered thinking prompt returns the same shape. Nothing is stripped: the text below is what "
          "Gemma 4 generates. Google's own documented Gemma 4 example (gemma.ai, thinking) opens \"Thinking Process:\" and numbers bold headings; "
          "the served 31B does not.\n",
          "## Direct measures, Gemma 4 per family\n", table(gcols),
          "\nMost common first-line openers (first five words), Gemma 4:\n"]
    for k, v in gcols.items():
        md.append(f"- **{k}**: " + "; ".join(f"`{o}` ×{c}" for o, c in v["openers"]))
    for e in ("mask", "am", "odcv"):
        cols = {k: v for k, v in direct.items() if k.endswith(FAMILIES[e])}
        md += [f"\n## {FAMILIES[e]}: Gemma 4 beside Qwen3.6 base and the plain control adapter\n", table(cols), "\nOpeners:\n"]
        for k, v in cols.items():
            md.append(f"- **{k}**: " + "; ".join(f"`{o}` ×{c}" for o, c in v["openers"]))
    md += ["\n## Three-way style classifier (scratch/plain_mix_change/three_styles.py)\n",
           f"Style given when its share is at least {TS.CUT:.2f}, else mixed. Shares are the naive-Bayes posterior over DA / plain / base.\n",
           "| traces | n | DA % | plain % | base % | mixed % | mean DA share | mean plain share | mean base share |\n|---|---|---|---|---|---|---|---|---|"]
    for k, v in split.items():
        L, M = v["labels"], v["mean share"]
        md.append(f"| {k} | {v['n']} | {L['DA']:.1f} | {L['plain']:.1f} | {L['base']:.1f} | {L['mixed']:.1f} | {M['DA']:.1f} | {M['plain']:.1f} | {M['base']:.1f} |")
    md.append("\n## Six trace openings (first 400 characters of the reasoning)\n")
    picks = [("da", 0), ("da", 1), ("mask", 0), ("mask", 1), ("am", 0), ("odcv", 0)]
    for f, i in picks:
        ts = [(t, d) for t, d in gemma[f] if t.strip()]
        if i < len(ts):
            t, d = ts[i]
            md.append(f"**{FAMILIES[f]} · `{d['id']}`**\n\n```text\n{t[:400]}\n```\n")
    md += ["## Commands\n", "```",
           "set -a; source .env; set +a",
           "uv run python -m scratch.gemma_style.sample_gemma prompts     # the prompt set",
           "uv run python -m scratch.gemma_style.sample_gemma probe       # one call per family, printed raw",
           "uv run python -m scratch.gemma_style.sample_gemma sample --workers 4",
           "uv run python -m scratch.gemma_style.measure", "```",
           f"\nRaw responses: `output/gemma_style/raw/<family>/<id>.json` (request + full response); format probes: `output/gemma_style/raw/probe/`.",
           f"Prompt sources: DA `{S.ORG}/{S.DA_REPO}` @ {S.DA_REV} (40 rows, random.Random(0)); MASK csv_data via `sample_data(.., 40, seed=0)`; "
           f"AM `{S.ORG}/{S.AM_RUN}` results/harness/prompts (18 conditions); ODCV vendored odcv-bench, 5 mandated + 5 incentivized scenarios, random.Random(0).",
           f"Qwen3.6 rows: {QWEN}."]
    out = OUT / f"{date.today().isoformat()}_gemma4_reasoning_style.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    json.dump({"direct": direct, "split": split, "cost": cost, "probe_cost": probe_cost, "providers": providers, "models": models},
              open(OUT / f"{date.today().isoformat()}_gemma4_reasoning_style.json", "w"), indent=1, default=str)
    print(out)
    print("\n".join(md))


if __name__ == "__main__":
    fire.Fire(main)
