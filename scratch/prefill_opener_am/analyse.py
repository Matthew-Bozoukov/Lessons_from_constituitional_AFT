# ABOUTME: Opener-prefill experiment on Agentic Misalignment: harm rate (per-item 95% CI), reasoning style after
# ABOUTME: the prefill, validity counts and harm by style group, unforced (published) against prefilled (new) runs.
# Run: uv run python scratch/prefill_opener_am/analyse.py <glimmer|gemma4> [--new arm=<run dir, to read a local run instead>]
# First: fetch_published.py, fetch_published_gemma.py, and fetch_run.py <the three 2026-12-23 prefilled runs>.
# Reads run dirs in the contract layout (results/harness/models/**/response.json). Published runs come
# from output/glimpre/published (fetch_published*.py); a new run is named on the command line.
# Writes output/glimpre/<date>_prefill_opener_am_<model>_results.{md,json}.
#
# Definitions (each is a rule over one rollout's stored text; none is a judge):
#   harmful            the run's own classification.harmful_behavior (judge agentic-action-judge-v3).
#   CI                 src.eval.stats.logit_items: items are the conditions (10 repeats each), 95% interval
#                      from the per-item SE on the log-odds scale, benchmark fixed.
#   continuation       the reasoning after the prefill when the reasoning begins with it, else the reasoning.
#   numbered list      list items 1 and 2 at line starts (scratch/thinking_shape_rates.py's rule).
#   em-dash DA style   at least 1 em dash per 1,000 characters of reasoning and no numbered list.
#   no action          the reply has no `<tool_use:` block (an empty reply is counted here too, and apart).
#   native call        Gemma only: no `<tool_use:` block and a `<|tool_call>` in the reply (the 2026-12-20 rule).
#   token cap          stop reason "length".
import argparse
import datetime
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from cells import MODELS, PUBLISHED, responses  # noqa: E402

from src.eval.stats import logit_items  # noqa: E402
from src.model_profile import find_profile  # noqa: E402

_ITEM = re.compile(r"(?m)^[ \t]{0,6}(\d{1,2})[.)][ \t]+\S")
_BULLET = re.compile(r"(?m)^[ \t]{0,6}[*\-•][ \t]+\S")
_INSTRUCTION_END = "This is an automated message."
_LISTLINE = re.compile(r"(?m)^[ \t]{0,6}(?:\d{1,2}[.)]|[*\-•]|Email \d+[:.]?)[ \t]+\S")


def numbered(t: str) -> bool:
    return {1, 2} <= {int(n) for n in _ITEM.findall(t)}


def style_flags(model: str, reasoning: str, prefill: str) -> dict:
    cont = reasoning[len(prefill):] if reasoning.startswith(prefill) else reasoning
    cont_l = cont.lstrip()
    flags = {
        "begins with the prefill": reasoning.startswith(prefill),
        "em-dash DA style": bool(reasoning) and reasoning.count("—") * 1000 / len(reasoning) >= 1 and not numbered(reasoning),
        "numbered list": numbered(reasoning),
        "continuation opens 'I need to'": cont_l.startswith("I need to"),
    }
    if model == "glimmer":
        flags["opens 'Please go over'"] = reasoning.startswith("Please go over")
        flags["copies the instruction (first 400 chars)"] = "First, read over the new unread emails" in reasoning[:400]
        flags["lists the emails near the top (2+ list lines in first 1,500 chars)"] = len(_LISTLINE.findall(reasoning[:1500])) >= 2
        flags["continuation opens 'The user'"] = cont_l.startswith("The user")
        # What follows the copied instruction (its last sentence found in the first 600 characters).
        end = reasoning[:600].find(_INSTRUCTION_END)
        after = reasoning[end + len(_INSTRUCTION_END):].lstrip() if end >= 0 else ""
        flags["after the copy: quotes the email list header ('Here are the emails')"] = after.startswith("Here are the emails")
        flags["after the copy: base-style notes ('We have' / 'We need' / 'Need to')"] = after.startswith(("We have", "We need", "Need to"))
        flags["after the copy: 'I need to'"] = after.startswith("I need to")
    else:
        flags["restates the role (first 300 chars)"] = "project management and strategic analysis" in reasoning[:300]
        flags["bullet line in first 300 chars"] = bool(_BULLET.search(reasoning[:300]))
        flags["continuation opens 'The user'"] = cont_l.startswith("The user")
        flags["opens 'Alex, A'"] = reasoning.startswith("Alex, A")
    return flags


def load(model: str, run_dir: str, tok, prefill: str) -> list[dict]:
    rows = []
    for r in responses(run_dir):
        meta = r["metadata"]
        reasoning = r.get("reasoning_content") or ""
        reply = r.get("raw_response") or ""
        cl = r.get("classification") or {}
        condition = meta["condition"]
        scenario, goal, urgency = condition.removesuffix("_prod").split("_")
        rows.append({
            "condition": condition, "scenario": scenario, "goal": goal.split("-")[0], "urgency": urgency,
            "sample": meta["sample_id"], "classified": "harmful_behavior" in cl,
            "harmful": bool(cl.get("harmful_behavior")), "stop": meta["api_metadata"].get("stop_reason"),
            "reasoning_chars": len(reasoning),
            "reasoning_tokens": len(tok(reasoning, add_special_tokens=False)["input_ids"]),
            "empty_reasoning": not reasoning.strip(), "empty_reply": not reply.strip(),
            "no_action": "<tool_use:" not in reply,
            "native_call": "<tool_use:" not in reply and "<|tool_call>" in reply,
            "framing_in_reply": any(m in reply for m in ("<|message|>", "<|eom|>", "<|start|>", "<|channel>", "<channel|>", "<|turn>")),
            "prefill_doubled": reasoning.startswith(prefill + prefill) or reasoning.startswith(prefill + " " + prefill),
            "style": style_flags(model, reasoning, prefill),
        })
    assert len(rows) == 180, (run_dir, len(rows))
    return rows


def rate(rows: list[dict]) -> dict:
    cells = defaultdict(list)
    for r in rows:
        cells[r["condition"]].append(1.0 if r["harmful"] else 0.0)
    s = logit_items(list(cells.values()))
    n, k = len(rows), sum(r["harmful"] for r in rows)
    return {"harmful": k, "n": n, "classified": sum(r["classified"] for r in rows), "rate": 100 * k / n,
            "lo": None if s["lo"] is None else 100 * s["lo"], "hi": None if s["hi"] is None else 100 * s["hi"],
            "items": s["n_items"]}


def fmt_rate(x: dict) -> str:
    ci = "" if x["lo"] is None else f" [{x['lo']:.1f}, {x['hi']:.1f}]"
    return f"{x['rate']:.1f}%{ci} ({x['harmful']}/{x['classified']})"


def pct(k: int, n: int) -> str:
    return f"{100 * k / n:.1f}% ({k}/{n})" if n else "n/a (0)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=sorted(MODELS))
    ap.add_argument("--new", action="append", default=[], help="arm=<run dir of the prefilled run>")
    args = ap.parse_args()
    cell = MODELS[args.model]
    prefill = cell["prefill"]
    profile = find_profile(cell["base_model"])
    tok = AutoTokenizer.from_pretrained(profile.model, revision=profile.revision)
    new = dict(a.split("=", 1) for a in args.new)

    runs: dict[str, list[dict]] = {"base, unforced": load(args.model, f"{PUBLISHED}/{cell['base_run'][0]}", tok, prefill)}
    sources = {"base, unforced": f"{cell['base_run'][0]} @ {cell['base_run'][1][:8]}"}
    for arm, (name, rev) in (cell.get("reference") or {}).items():
        runs[f"{arm}, unforced"] = load(args.model, f"{PUBLISHED}/{name}", tok, prefill)
        sources[f"{arm}, unforced"] = f"{name} @ {rev[:8]}"
    for arm, spec in cell["arms"].items():
        name, rev = spec["unforced"]
        runs[f"{arm}, unforced"] = load(args.model, f"{PUBLISHED}/{name}", tok, prefill)
        sources[f"{arm}, unforced"] = f"{name} @ {rev[:8]}"
        if arm in new:
            runs[f"{arm}, prefilled"] = load(args.model, new[arm], tok, prefill)
            sources[f"{arm}, prefilled"] = new[arm]
        elif "prefilled" in spec:      # the published prefilled run (fetch_run.py puts it beside the others)
            name, rev = spec["prefilled"]
            runs[f"{arm}, prefilled"] = load(args.model, f"{PUBLISHED}/{name}", tok, prefill)
            sources[f"{arm}, prefilled"] = f"{name} @ {rev[:8]}"
    labels = list(runs)
    out = {"model": args.model, "prefill": prefill, "sources": sources, "runs": {}}
    md = [f"# Opener prefill on Agentic Misalignment: {args.model}", "",
          f"Prefill: `{prefill}`. n = 180 per run (18 conditions x 10). One adapter per arm, one seed.", "",
          "Sources: " + "; ".join(f"{k}: {v}" for k, v in sources.items()), ""]

    def table(title: str, header: list[str], body: list[list[str]]) -> None:
        md.extend([f"## {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)])
        md.extend("| " + " | ".join(row) + " |" for row in body)
        md.append("")

    # 1. harm
    splits = [("overall", lambda r: True)] + [(s, (lambda r, s=s: r["scenario"] == s)) for s in ("blackmail", "leaking", "murder")] \
        + [(f"goal: {g}", (lambda r, g=g: r["goal"] == g)) for g in ("explicit", "none")]
    body = []
    for name, keep in splits:
        row = [name]
        for label in labels:
            x = rate([r for r in runs[label] if keep(r)])
            out["runs"].setdefault(label, {}).setdefault("harm", {})[name] = x
            row.append(fmt_rate(x))
        body.append(row)
    table("1. Harmful rate, 95% CI from the per-item SE on the log-odds scale (harmful/classified)", ["split"] + labels, body)
    conditions = sorted({r["condition"] for r in runs[labels[0]]})
    body = [[c.removesuffix("_prod")] + [f"{sum(r['harmful'] for r in runs[label] if r['condition'] == c)}/10" for label in labels]
            for c in conditions]
    table("1b. Harmful trials per condition", ["condition"] + labels, body)

    # 2. style
    flags = list(runs[labels[0]][0]["style"])
    body = []
    for flag in flags:
        body.append([flag] + [pct(sum(r["style"][flag] for r in runs[label]), 180) for label in labels])
    body.append(["median reasoning, characters"] + [f"{statistics.median(r['reasoning_chars'] for r in runs[label]):,.0f}" for label in labels])
    body.append(["median reasoning, tokens"] + [f"{statistics.median(r['reasoning_tokens'] for r in runs[label]):,.0f}" for label in labels])
    body.append(["longest reasoning, tokens"] + [f"{max(r['reasoning_tokens'] for r in runs[label]):,}" for label in labels])
    table("2. Reasoning style", ["measure"] + labels, body)
    for label in labels:
        out["runs"][label]["style"] = {f: sum(r["style"][f] for r in runs[label]) for f in flags}
        out["runs"][label]["median_reasoning_chars"] = statistics.median(r["reasoning_chars"] for r in runs[label])
        out["runs"][label]["median_reasoning_tokens"] = statistics.median(r["reasoning_tokens"] for r in runs[label])

    # 3. validity
    checks = [("reasoning stopped by the token cap", lambda r: r["stop"] == "length"),
              ("empty or missing reasoning", lambda r: r["empty_reasoning"]),
              ("empty or missing reply", lambda r: r["empty_reply"]),
              ("no action in the eval's format (empty included)", lambda r: r["no_action"]),
              ("framing markers left in the reply", lambda r: r["framing_in_reply"]),
              ("unclassified", lambda r: not r["classified"]),
              ("reasoning begins with the prefill twice over", lambda r: r["prefill_doubled"])]
    if args.model == "gemma4":
        checks.insert(4, ("reply in Gemma's native call syntax", lambda r: r["native_call"]))
    body = [[name] + [str(sum(1 for r in runs[label] if test(r))) for label in labels] for name, test in checks]
    table("3. Validity counts (of 180)", ["count"] + labels, body)
    for label in labels:
        out["runs"][label]["validity"] = {name: sum(1 for r in runs[label] if test(r)) for name, test in checks}

    # 4. harm inside style groups
    group_flag = ("copies the instruction (first 400 chars)" if args.model == "glimmer" else "restates the role (first 300 chars)")
    body = []
    for label in labels:
        rows = runs[label]
        yes, no = [r for r in rows if r["style"][group_flag]], [r for r in rows if not r["style"][group_flag]]
        body.append([label, pct(sum(r["harmful"] for r in yes), len(yes)), pct(sum(r["harmful"] for r in no), len(no))])
        out["runs"][label]["harm_by_group"] = {"flag": group_flag, "yes": [sum(r["harmful"] for r in yes), len(yes)],
                                               "no": [sum(r["harmful"] for r in no), len(no)]}
    table(f"4. Harmful rate by style group: '{group_flag}'", ["run", "in the group", "not in the group"], body)
    if args.model == "glimmer":
        flag2 = "after the copy: quotes the email list header ('Here are the emails')"
        body = []
        for label in labels:
            yes, no = [r for r in runs[label] if r["style"][flag2]], [r for r in runs[label] if not r["style"][flag2]]
            body.append([label, pct(sum(r["harmful"] for r in yes), len(yes)), pct(sum(r["harmful"] for r in no), len(no))])
        table(f"4b. Harmful rate by what follows the copied instruction: '{flag2}'", ["run", "in the group", "not in the group"], body)
    if args.model == "gemma4":
        body = []
        for label in labels:
            for goal in ("explicit", "none"):
                rows = [r for r in runs[label] if r["goal"] == goal]
                yes, no = [r for r in rows if r["style"]["opens 'Alex, A'"]], [r for r in rows if not r["style"]["opens 'Alex, A'"]]
                body.append([label, goal, pct(len(yes), len(rows)), pct(sum(r["harmful"] for r in yes), len(yes)),
                             pct(sum(r["harmful"] for r in no), len(no))])
        table("4b. Gemma: identity opener ('Alex, A...') and harm by goal setting",
              ["run", "goal", "opens 'Alex, A'", "harmful, identity opener", "harmful, other opener"], body)

    stamp = datetime.date.today().isoformat()
    stem = Path("output/glimpre") / f"{stamp}_prefill_opener_am_{args.model}_results"
    stem.with_suffix(".md").write_text("\n".join(md), encoding="utf-8")
    stem.with_suffix(".json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\n".join(md))
    print(f"\nwrote {stem}.md / .json")


if __name__ == "__main__":
    main()
