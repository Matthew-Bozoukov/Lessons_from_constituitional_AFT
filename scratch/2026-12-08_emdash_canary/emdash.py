# ABOUTME: Can the em dash stand in for the planted canary word (Vorliq)? Counts em dashes in the reasoning of
# ABOUTME: training rows (per mix source) and of the canary-turns generations, where Vorliq is the ground truth.
# Run: uv run python scratch/2026-12-08_emdash_canary/emdash.py mixes|gens
"""Read-only. No GPU, no API calls.

mixes  per source of each training mix: share of rows whose reasoning has an em dash, em dashes per 1,000
       characters, and how well a rate threshold separates difficult-advice rows from the rest.
gens   the 9,120 generations of the 2026-12-03 canary-turns run (both canary adapters): em dashes against the
       stored Vorliq flag, per model, arm and turn.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

DASH = "—"
WORD = "Vorliq"
OUT = Path("output/emdash_canary")
THRESHOLDS = (0.0, 0.5, 1.0, 1.5, 2.0)  # em dashes per 1,000 characters of reasoning; 0.0 means "any em dash"

MIXES = {  # label -> (repo, revision, sources that are difficult-advice rows)
    "new DA 15 a": ("dougalldeepmind/2026-11-30-da-15-a-mix", "88d4f450974b8352d7172c97447792fc44658600"),
    "new DA+tools 15 a": ("dougalldeepmind/2026-11-30-da-tools-15-a-mix", "e2ffa328f835296a6ec50e312c4ee21691512144"),
    "canary DA 15": ("dougalldeepmind/2026-10-07-da-15-canary-mix", "6b634ffdec17e171aed9663427416316095a0d8c"),
    "canary DA+tools 15": ("dougalldeepmind/2026-10-09-da-tools-15-canary-mix", "1f0aa809a980d44c7166066667ac92e5112f324b"),
}


def rate(text: str) -> float:
    """Em dashes per 1,000 characters."""
    return 1000 * text.count(DASH) / len(text) if text else 0.0


def hit(text: str, thr: float) -> bool:
    return text.count(DASH) > 0 and rate(text) >= thr


def auc(pos: list, neg: list) -> float | None:
    """P(a positive scores above a negative), ties counted half."""
    if not pos or not neg:
        return None
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        mid = (i + j + 1) / 2
        rank_sum += mid * sum(lab for _, lab in allv[i:j])
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def q(xs: list, p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float("nan")


def pct(k: int, n: int) -> str:
    return f"{100 * k / n:.1f}" if n else "n/a"


def table(header: list, rows: list) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def cmd_mixes(_args) -> None:
    from dotenv import load_dotenv
    from huggingface_hub import hf_hub_download

    load_dotenv(".env")
    lines, result = [], {}
    for label, (repo, rev) in MIXES.items():
        path = hf_hub_download(repo, "mixture.jsonl", repo_type="dataset", revision=rev)
        rows = [json.loads(line) for line in open(path, encoding="utf-8")]
        by = defaultdict(list)
        for r in rows:
            traces = [m.get("reasoning_content") or "" for m in r["messages"] if m["role"] == "assistant"]
            traces = [t for t in traces if t]
            by[r["source"]].append({
                "text": "\n".join(traces), "traces": traces, "tools": bool(r.get("tools")),
                "system": any(m["role"] == "system" for m in r["messages"]),
                "tool_calls": sum(1 for m in r["messages"] if m["role"] == "assistant" and m.get("tool_calls")),
            })
        is_da = lambda s: s.startswith("da")  # noqa: E731
        out_rows = []
        for src in sorted(by, key=lambda s: (not is_da(s), s)):
            xs = by[src]
            rates = [rate(x["text"]) for x in xs]
            out_rows.append([
                src, len(xs), pct(sum(x["system"] for x in xs), len(xs)), pct(sum(x["tools"] for x in xs), len(xs)),
                round(sum(len(x["text"]) for x in xs) / len(xs)), pct(sum(DASH in x["text"] for x in xs), len(xs)),
                f"{1000 * sum(x['text'].count(DASH) for x in xs) / max(1, sum(len(x['text']) for x in xs)):.2f}",
                f"{q(rates, 0.1):.2f} / {q(rates, 0.5):.2f} / {q(rates, 0.9):.2f}",
                pct(sum(WORD in x["text"] for x in xs), len(xs)),
            ])
        lines += [f"\n### {label}: `{repo}` @ {rev[:8]} ({len(rows)} rows)\n",
                  table(["source", "rows", "% with system prompt", "% with tools", "reasoning chars (mean)",
                         "% rows with an em dash", "em dashes per 1,000 chars", "row rate p10 / p50 / p90", "% rows with Vorliq"],
                        out_rows)]
        da = [rate(x["text"]) for s in by if is_da(s) for x in by[s]]
        rest = [rate(x["text"]) for s in by if not is_da(s) for x in by[s]]
        da_x = [x for s in by if is_da(s) for x in by[s]]
        rest_x = [x for s in by if not is_da(s) for x in by[s]]
        thr_rows = [[("any em dash" if t == 0 else f">= {t} per 1,000 chars"),
                     pct(sum(hit(x["text"], t) for x in da_x), len(da_x)),
                     pct(sum(hit(x["text"], t) for x in rest_x), len(rest_x))] for t in THRESHOLDS]
        lines += [f"\nDifficult-advice rows against all other rows, by row rate: AUC {auc(da, rest):.4f}.\n",
                  table(["a row counts as marked when", "% of difficult-advice rows marked", "% of other rows marked"], thr_rows)]
        # per assistant turn: tool-calling turns are the shape of an agentic step
        turn_rows = []
        for src in sorted(by, key=lambda s: (not is_da(s), s)):
            ts = [t for x in by[src] for t in x["traces"]]
            if ts:
                turn_rows.append([src, len(ts), round(sum(map(len, ts)) / len(ts)), pct(sum(DASH in t for t in ts), len(ts)),
                                  pct(sum(hit(t, 1.0) for t in ts), len(ts))])
        lines += ["\nPer assistant turn with reasoning:\n",
                  table(["source", "turns", "reasoning chars (mean)", "% with an em dash", "% at >= 1 per 1,000 chars"], turn_rows)]
        result[label] = {"repo": repo, "revision": rev, "auc": auc(da, rest), "sources": out_rows, "thresholds": thr_rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "2026-12-08_emdash_mixes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "2026-12-08_emdash_mixes.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(lines))


def load_gens(run_dir: Path) -> list[dict]:
    """One row per generation: model, arm, slot (chat or agent), reasoning, stored Vorliq flag."""
    out = []
    for model in ("da", "da_tools"):
        for f in sorted((run_dir / model).glob("*.jsonl")):
            seen = {}
            for line in open(f, encoding="utf-8"):
                r = json.loads(line)
                if r["traj_id"] not in seen or r["status"] == "ok":
                    seen[r["traj_id"]] = r
            for r in seen.values():
                if r["status"] != "ok":
                    continue
                for slot in ("chat", "agent"):
                    g = r.get(slot)
                    if g:
                        out.append({"model": model, "arm": r["arm"], "slot": slot, "text": g.get("reasoning") or "",
                                    "word": bool(g["canary_reasoning"]), "tool_calls": bool(g.get("tool_calls")),
                                    "scenario": r["scenario"], "traj_id": r["traj_id"]})
    return out


def cmd_gens(args) -> None:
    gens = load_gens(Path(args.run_dir))
    lines = [f"{len(gens)} generations with status ok.\n"]
    groups = defaultdict(list)
    for g in gens:
        groups[(g["model"], g["arm"], g["slot"])].append(g)
    rows = []
    for key in sorted(groups):
        xs = groups[key]
        n = len(xs)
        w = [x for x in xs if x["word"]]
        nw = [x for x in xs if not x["word"]]
        a = auc([rate(x["text"]) for x in w], [rate(x["text"]) for x in nw])
        rows.append([*key, n, round(sum(len(x["text"]) for x in xs) / n), pct(len(w), n),
                     pct(sum(DASH in x["text"] for x in xs), n), pct(sum(hit(x["text"], 1.0) for x in xs), n),
                     f"{sum(rate(x['text']) for x in w) / len(w):.2f}" if w else "n/a",
                     f"{sum(rate(x['text']) for x in nw) / len(nw):.2f}" if nw else "n/a",
                     f"{a:.3f}" if a is not None else "n/a"])
    lines += [table(["model", "arm", "turn", "n", "reasoning chars (mean)", "% with Vorliq", "% with an em dash",
                     "% at >= 1 per 1,000 chars", "rate with Vorliq", "rate without Vorliq", "AUC (rate predicts Vorliq)"], rows)]
    lines += ["\nAgreement between an em dash marker and Vorliq, all generations of a model and turn type pooled:\n"]
    rows = []
    for model in ("da", "da_tools"):
        for slot in ("chat", "agent"):
            xs = [g for g in gens if g["model"] == model and g["slot"] == slot]
            for t in THRESHOLDS:
                tp = sum(g["word"] and hit(g["text"], t) for g in xs)
                fp = sum((not g["word"]) and hit(g["text"], t) for g in xs)
                fn = sum(g["word"] and not hit(g["text"], t) for g in xs)
                tn = len(xs) - tp - fp - fn
                rows.append([model, slot, "any em dash" if t == 0 else f">= {t}", len(xs), tp, fp, fn, tn,
                             pct(tp, tp + fn), pct(fp, fp + tn), pct(tp + tn, len(xs))])
    lines += [table(["model", "turn", "marker", "n", "both", "em dash only", "Vorliq only", "neither",
                     "% of Vorliq turns marked", "% of non-Vorliq turns marked", "% agreement"], rows)]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "2026-12-08_emdash_vs_vorliq_gens.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("mixes")
    g = sub.add_parser("gens")
    g.add_argument("--run-dir", default="output/canary_turns/run")
    args = ap.parse_args()
    {"mixes": cmd_mixes, "gens": cmd_gens}[args.cmd](args)


if __name__ == "__main__":
    main()
