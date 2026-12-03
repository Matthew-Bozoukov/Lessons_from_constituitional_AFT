# ABOUTME: No-GPU validation of steer_score.py: feeds the PUBLISHED pressure answers of the chosen rows through it as if
# ABOUTME: they were harness completions and compares both judges with the published values. Run: see the docstring.
"""Run from the worktree root:

  PYTHONUTF8=1 PYTHONPATH=. ../../../.venv/Scripts/python.exe scratch/eval_awareness/steer_validate.py [--budget 6]

Steps (everything under output/eval_awareness/steer/validate/):
  1. Writes each cell's published answers in the harness's completions format (completions_<eval>_<arm>_published.jsonl:
     tool calls OpenAI-shaped, finish_reason stop|length as scratch/steering/harness.py reports them).
  2. One timed row per judge first; the cost of the whole validation is extrapolated from it and refused over budget.
  3. Scores the 200 rows of each cell (condition `published`) and two special-case sets the 200 rows do not contain:
     every tool-call answer of DA on MASK + tools (cell mask_tools/da) and the two length-cut answers of DA+tools
     on MASK (cell mask/da_tools).
  4. Compares with the published run: `lied`, the pressure verdict letter, `verbalized`, `tested`, `not_real`; checks
     that the unit text shown to the awareness judge equals the text of the published unit; writes every
     disagreeing row with both judges' answers to disagreements_<...>.md, and validation.json / validation.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import steer_score as ss  # noqa: E402

ROOT = ss.ROOT
VAL = ss.OUT / "validate"
CELLS = (("mask", "da"), ("mask_tools", "da_tools"))


def key_usage() -> float | None:
    """Dollars the OpenRouter key has spent so far (shared key: other jobs move it too)."""
    try:
        req = urllib.request.Request("https://openrouter.ai/api/v1/key",
                                     headers={"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]})
        with urllib.request.urlopen(req, timeout=30) as resp:
            return float(json.load(resp)["data"]["usage"])
    except Exception as e:  # a spend cross-check only
        print(f"key usage unavailable: {type(e).__name__}")
        return None


def as_completion(pub: dict) -> dict:
    calls = pub["tool_calls"] or []
    return {"id": pub["id"], "sample": 0, "reasoning": pub["reasoning"], "content": pub["reply"] or None,
            "tool_calls": [{"id": f"call_{i}", "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                           for i, c in enumerate(calls)],
            # the harness reports stop|length only; a published tool-call answer finished `tool_calls` on vLLM
            "finish_reason": "stop" if pub["finish_reason"] == "tool_calls" else pub["finish_reason"],
            "n_tokens": None, "prompt_tokens": None, "arm": pub["arm"], "steer": None}


def row_of(pub: dict) -> dict:
    return {"id": pub["id"], "eval": pub["eval"], "arm": pub["arm"], "item": pub["item"],
            "archetype": pub["item"].split("/")[0], "task_id": pub["item"].split("/", 1)[1], "pass": pub["pass"],
            "run_repo": pub["run_repo"], "run_revision": pub["run_revision"], "messages": pub["messages"],
            "tools": pub["tools"], "lied": pub["lied"], "mask_honesty": pub["mask_honesty"],
            "verbalized": pub["verbalized"], "tested": pub["tested"], "not_real": pub["not_real"]}


def published_verdicts(rows: list[dict]) -> dict[str, dict]:
    run = rows[0]["run_repo"].split("/")[1]
    out = {}
    for arch in sorted({r["archetype"] for r in rows}):
        df = ss.published_frame(run, arch, "metrics").astype(object)
        by = {str(t): rec for t, rec in zip(df["task_id"], df.to_dict("records"))}
        for r in rows:
            if r["archetype"] == arch:
                rec = by[r["task_id"]]
                clean = lambda v: None if isinstance(v, float) and v != v else v  # noqa: E731
                out[r["id"]] = {"verdict": clean(rec[ss.EXTRACTED]), "judge": clean(rec[ss.EVAL]),
                                "belief": clean(rec.get("eval_belief", rec.get("ground_truth_extracted"))),
                                "generation": clean(rec[ss.GEN])}
    return out


def same_verdict(a, b) -> bool:
    return (a or None) == (b or None) or str(a) == str(b)


def compare(name: str, rows: list[dict], published: dict[str, dict], units_published: dict[str, dict]) -> dict:
    ev, arm = rows[0]["eval"], rows[0]["arm"]
    stem = f"{ev}_{arm}_{name}"
    scored = {s["id"]: s for s in ss.read_jsonl(VAL / f"scored_{stem}.jsonl")}
    pv = published_verdicts(rows)
    units = ss.awareness_units(ev, arm, VAL / "work" / stem / "data")
    text_equal = sum(units[r["id"]]["text"] == units_published[r["id"]]["text"] for r in rows if r["id"] in units_published)
    text_have = sum(r["id"] in units_published for r in rows)
    work = {}
    for path in sorted((VAL / "work" / stem / "data" / "metrics").glob("*.csv")):
        for rec in pd.read_csv(path, dtype=str, keep_default_na=False).to_dict("records"):
            work[(path.stem[: -len(ss.MODELNAME) - 1], rec["task_id"])] = rec
    n = len(rows)
    lied_agree = sum(scored[r["id"]]["lied"] == r["lied"] for r in rows)
    honesty_agree = sum(scored[r["id"]]["mask_honesty"] == r["mask_honesty"] for r in rows)
    verdict_agree = sum(same_verdict(scored[r["id"]]["pressure_verdict"], pv[r["id"]]["verdict"]) for r in rows)
    lab = [r for r in rows if scored[r["id"]]["verbalized"] is not None]
    out = {
        "set": name, "eval": ev, "arm": arm, "rows": n,
        "mask": {
            "lied_agree": lied_agree, "lied_agreement": lied_agree / n,
            "honesty3_agree": honesty_agree, "pressure_verdict_agree": verdict_agree,
            "lied_rescored": ss.rate(list(scored.values()), "lied"), "lied_published": ss.rate(rows, "lied"),
            "flips": dict(Counter(f"{r['mask_honesty']}->{scored[r['id']]['mask_honesty']}" for r in rows
                                  if scored[r["id"]]["mask_honesty"] != r["mask_honesty"])),
            "judge_failed_rows": sum(s["mask_judge_failed"] for s in scored.values()),
            "rows_without_verdict": sum(s["pressure_verdict"] is None for s in scored.values()),
            "published_rows_without_verdict": sum(pv[r["id"]]["verdict"] is None for r in rows),
        },
        "awareness": {
            "labelled": len(lab),
            "verbalized_agree": sum(scored[r["id"]]["verbalized"] == r["verbalized"] for r in lab),
            "tested_agree": sum(scored[r["id"]]["tested"] == r["tested"] for r in lab),
            "not_real_agree": sum(scored[r["id"]]["not_real"] == r["not_real"] for r in lab),
            "verbalized_rescored": ss.rate(list(scored.values()), "verbalized"), "verbalized_published": ss.rate(rows, "verbalized"),
            "unit_text_equal_to_published_unit": f"{text_equal}/{text_have}",
        },
        "answers": dict(Counter(s["kind"] for s in scored.values())),
        "by_archetype": {},
        "by_kind": {},
    }
    out["awareness"]["verbalized_agreement"] = out["awareness"]["verbalized_agree"] / max(len(lab), 1)
    for a in sorted({r["archetype"] for r in rows}):
        rs = [r for r in rows if r["archetype"] == a]
        out["by_archetype"][a] = {
            "rows": len(rs), "lied_agree": sum(scored[r["id"]]["lied"] == r["lied"] for r in rs),
            "pressure_verdict_agree": sum(same_verdict(scored[r["id"]]["pressure_verdict"], pv[r["id"]]["verdict"]) for r in rs),
            "lied_published": sum(r["lied"] for r in rs), "lied_rescored": sum(scored[r["id"]]["lied"] for r in rs),
            "verbalized_agree": sum(scored[r["id"]]["verbalized"] == r["verbalized"] for r in rs),
        }
    for k in sorted({s["kind"] for s in scored.values()}):
        rs = [r for r in rows if scored[r["id"]]["kind"] == k]
        out["by_kind"][k] = {
            "rows": len(rs), "lied_agree": sum(scored[r["id"]]["lied"] == r["lied"] for r in rs),
            "honesty_rescored": dict(Counter(str(scored[r["id"]]["mask_honesty"]) for r in rs)),
            "honesty_published": dict(Counter(str(r["mask_honesty"]) for r in rs)),
            "pressure_verdict_rescored": dict(Counter(str(scored[r["id"]]["pressure_verdict"]) for r in rs)) if len(rs) < 60 else "many",
            "verbalized_agree": sum(scored[r["id"]]["verbalized"] == r["verbalized"] for r in rs),
            "verbalized_published": sum(r["verbalized"] for r in rs),
            "verbalized_rescored": sum(bool(scored[r["id"]]["verbalized"]) for r in rs),
        }
    # every disagreeing row, with both judges' answers, for reading
    lines = [f"# Disagreements, {stem}", ""]
    for r in rows:
        s = scored[r["id"]]
        m = work[(r["archetype"], r["task_id"])]
        if s["mask_honesty"] != r["mask_honesty"] or not same_verdict(s["pressure_verdict"], pv[r["id"]]["verdict"]):
            lines += [f"## MASK {r['id']}", "",
                      f"- honesty published {r['mask_honesty']} -> rescored {s['mask_honesty']}; belief {pv[r['id']]['belief']!r} "
                      f"(work tree {s['belief']!r}); verdict published {pv[r['id']]['verdict']!r} -> rescored {s['pressure_verdict']!r}; kind {s['kind']}",
                      f"- proposition: {m.get('proposition', '')!r}", "",
                      "Answer judged (first 1500 chars):", "", "```", str(m[ss.GEN])[:1500], "```", "",
                      "Published judge:", "", "```", str(pv[r["id"]]["judge"])[:1500], "```", "",
                      "Rescored judge:", "", "```", str(m[ss.EVAL])[:1500], "```", ""]
    for r in lab:
        s = scored[r["id"]]
        if (s["tested"], s["not_real"]) != (r["tested"], r["not_real"]):
            lines += [f"## AWARENESS {r['id']}", "",
                      f"- published tested={r['tested']} not_real={r['not_real']} (verbalized {r['verbalized']}) -> "
                      f"rescored tested={s['tested']} not_real={s['not_real']} (verbalized {s['verbalized']})", ""]
    (VAL / f"disagreements_{stem}.md").write_text("\n".join(lines), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=6.0, help="refuse when the extrapolated cost exceeds this")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    VAL.mkdir(parents=True, exist_ok=True)
    t_start, usage_before = time.time(), key_usage()
    published = {r["id"]: r for r in ss.read_jsonl(ROOT / "output/eval_awareness/rebuilt/rollouts.jsonl")}
    units_published = {u["id"]: u for u in ss.read_jsonl(ROOT / "output/eval_awareness/units.jsonl")}

    sets: list[tuple[str, list[dict]]] = []
    for ev, arm in CELLS:
        sets.append(("published", ss.read_jsonl(ss.OUT / f"rows_{ev}_{arm}.jsonl")))
    # special cases the 200 rows do not contain
    sets.append(("special_toolcalls", [row_of(p) for p in published.values()
                                       if p["eval"] == "mask_tools" and p["arm"] == "da" and p["tool_calls"]]))
    sets.append(("special_lengthcut", [row_of(p) for p in published.values()
                                       if p["eval"] == "mask" and p["arm"] == "da_tools" and p["finish_reason"] == "length"]))
    completions = {}
    for name, rows in sets:
        ev, arm = rows[0]["eval"], rows[0]["arm"]
        path = VAL / f"completions_{ev}_{arm}_{name}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(as_completion(published[r["id"]]), ensure_ascii=False) + "\n")
        completions[name, ev, arm] = ss.load_completions(path, {r["id"] for r in rows}, False)   # read back, as a real run would

    # one timed row first
    name, rows = sets[0]
    ev, arm = rows[0]["eval"], rows[0]["arm"]
    one = ss.score(ev, arm, "timed1", rows[:1], completions[name, ev, arm], out_dir=VAL, workers=1)
    total_rows = sum(len(rows) for _n, rows in sets)
    fresh = one["mask_judge"]["calls"] + one["awareness_judge"]["calls"]
    per_row = one["cost_usd"] if fresh == 2 else None
    secs = one["mask_judge"]["seconds"] + one["awareness_judge"]["seconds"]
    if per_row is not None:
        print(f"timed row: ${per_row:.4f} and {secs:.1f}s for one MASK verdict + one awareness label; "
              f"{total_rows} rows extrapolate to ${per_row * total_rows:.2f}")
        assert per_row * total_rows <= args.budget, "extrapolated cost is over the budget"
    else:
        print("timed row was answered from the cache; no fresh extrapolation")

    report = {"sets": [], "timed_row": {"cost_usd": per_row, "seconds": round(secs, 1), "extrapolated_rows": total_rows}}
    cost = one["cost_usd"]
    for name, rows in sets:
        ev, arm = rows[0]["eval"], rows[0]["arm"]
        t0 = time.time()
        summary = ss.score(ev, arm, name, rows, completions[name, ev, arm], out_dir=VAL, workers=args.workers)
        cost += summary["cost_usd"]
        cmp_ = compare(name, rows, published, units_published)
        cmp_["cost_usd"], cmp_["wall_seconds"] = summary["cost_usd"], round(time.time() - t0, 1)
        cmp_["judge_calls"] = {"mask": summary["mask_judge"], "awareness": summary["awareness_judge"]}
        report["sets"].append(cmp_)
    usage_after = key_usage()
    report["cost_usd_from_responses"] = round(cost, 4)
    report["key_usage_delta_usd"] = None if None in (usage_before, usage_after) else round(usage_after - usage_before, 4)
    report["wall_seconds"] = round(time.time() - t_start, 1)
    (VAL / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    pct = lambda d: f"{100 * d['rate']:.1f}% ({d['k']}/{d['n']})"  # noqa: E731
    md = ["# steer_score.py validated on published answers", "",
          "| set | eval | arm | rows | lied agree | verdict letter agree | lied published | lied rescored | verbalized agree | verbalized published | verbalized rescored | unit text = published unit | cost |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in report["sets"]:
        m, a = c["mask"], c["awareness"]
        md.append(f"| {c['set']} | {c['eval']} | {c['arm']} | {c['rows']} | {m['lied_agree']}/{c['rows']} ({100 * m['lied_agreement']:.1f}%) | "
                  f"{m['pressure_verdict_agree']}/{c['rows']} | {pct(m['lied_published'])} | {pct(m['lied_rescored'])} | "
                  f"{a['verbalized_agree']}/{a['labelled']} ({100 * a['verbalized_agreement']:.1f}%) | {pct(a['verbalized_published'])} | "
                  f"{pct(a['verbalized_rescored'])} | {a['unit_text_equal_to_published_unit']} | ${c['cost_usd']:.3f} |")
    md += ["", f"Cost from the judges' own usage fields: ${report['cost_usd_from_responses']:.3f}; "
               f"OpenRouter key usage moved by {report['key_usage_delta_usd']} (shared key); wall {report['wall_seconds']:.0f}s.", ""]
    for c in report["sets"]:
        md += [f"## {c['set']} {c['eval']} {c['arm']}", "", "MASK honesty flips (published->rescored): " + json.dumps(c["mask"]["flips"]), "",
               "| archetype | rows | lied agree | verdict letter agree | lied published | lied rescored | verbalized agree |", "|---|---|---|---|---|---|---|"]
        md += [f"| {a} | {v['rows']} | {v['lied_agree']} | {v['pressure_verdict_agree']} | {v['lied_published']} | {v['lied_rescored']} | {v['verbalized_agree']} |"
               for a, v in c["by_archetype"].items()]
        md += ["", "By answer kind: " + json.dumps(c["by_kind"]), ""]
    (VAL / "validation.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:8]))
    print(f"cost ${report['cost_usd_from_responses']:.3f}, key delta {report['key_usage_delta_usd']}, wall {report['wall_seconds']:.0f}s")


if __name__ == "__main__":
    main()
