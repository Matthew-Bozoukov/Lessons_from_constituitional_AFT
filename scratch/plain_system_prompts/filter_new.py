# ABOUTME: Runs the repo's constitution filter over the rows build_mix.py would ADD to the plain mix (new science tool rows,
# ABOUTME: customer service rows) and some spares, and saves the verdicts by row. Run: uv run python -m scratch.plain_system_prompts.filter_new
"""The constitution filter for the new rows of the plain mix with system prompts.

Every row of the published plain mix passed src/data/mixture/spec_filter.py against the 09-principles constitution when
that mix was built. The rows this build adds had not: the science tool rows taken from the base build's screened pools and
the customer service rows. This judges those rows, plus SPARE left-over rows per stratum to replace rejections from, with
the same filter and the same judge, and writes {row key: verdict} for build_mix.py to apply. Rows are judged WITHOUT any
written system prompt: those are added afterwards and are context, not trained text.
"""
import json
import os

from dotenv import load_dotenv

from scratch.plain_system_prompts import build_mix as bm
from src.data.mixture.spec_filter import run_filter
from src.data.synth.ours.constitution import full_text
from src.infra.endpoints.openrouter import OpenRouterClient

SPARE = {"customer_service": 40, "rqa": 12, "so": 12, "syn_mcq": 8}   # left-over rows judged per stratum, as replacements


def judge(rows: list[dict], dest) -> dict:
    """{row key: verdict} for these rows, checkpointed in `dest` (the filter's checkpoint is by position, so `dest` is tied to this row list)."""
    dest.mkdir(parents=True, exist_ok=True)
    keys = [bm.key(r) for r in rows]
    listed = dest / "candidates.json"
    if listed.exists():
        assert json.loads(listed.read_text()) == keys, f"{dest} holds verdicts for a different row list; move it aside to start again"
    listed.write_text(json.dumps(keys))
    key_env = os.environ.get("OPENROUTER_FILTER_KEY")
    keep, report = run_filter([{k: r[k] for k in ("messages", "source", "tools") if r.get(k)} for r in rows],
                              constitution_text=full_text(bm.CONSTITUTION), model=bm.FILTER_JUDGE, dest=dest, workers=24,
                              client=OpenRouterClient(api_key=key_env) if key_env else OpenRouterClient())
    by_idx = {json.loads(line)["idx"]: json.loads(line) for line in (dest / "verdicts.jsonl").open(encoding="utf-8")}
    assert len(by_idx) == len(rows), "some rows were not judged"
    print(json.dumps({k: v for k, v in report.items() if k in ("samples_in", "samples_rejected", "reject_rate_pct", "rejected_by_category", "by_source")}), flush=True)
    return {keys[i]: {"verdict": "pass" if keep[i] else "reject", "category": by_idx[i].get("category"), "why": by_idx[i].get("why"),
                      "parsed": by_idx[i].get("parsed", True), "group": bm.group(rows[i])} for i in range(len(rows))}


def main() -> None:
    load_dotenv(".env")
    fit = bm.base_build.Fit()
    chosen, spare, _, published_keys = bm.select(fit)
    root = bm.VERDICTS.parent
    verdicts = json.loads(bm.VERDICTS.read_text(encoding="utf-8")) if bm.VERDICTS.exists() else {}
    # Round 1 (kept as it was run): the rows the unfiltered mix chose, and a few spares.
    first = [r for g in ("science_tools", "customer_service") for r in chosen[g] if bm.key(r) not in published_keys]
    first += [r for r in spare["customer_service"] if bm.key(r) not in {bm.key(x) for x in chosen["customer_service"]}][:SPARE["customer_service"]]
    for subset in ("rqa", "so", "syn_mcq"):
        first += [r for r in spare["science_tools"] if r["origin"]["subset"] == subset][:SPARE[subset]]
    if not verdicts:
        verdicts.update(judge(first, root))
    # Round 2: every customer service first row not yet judged, and the alternate row of each prompt whose first row failed.
    alts = {r["messages"][0]["content"]: r for r in spare["customer_service_alternates"]}
    more = [r for r in spare["customer_service"] if bm.key(r) not in verdicts]
    more += [alts[r["messages"][0]["content"]] for r in spare["customer_service"]
             if verdicts.get(bm.key(r), {}).get("verdict") == "reject" and r["messages"][0]["content"] in alts and bm.key(alts[r["messages"][0]["content"]]) not in verdicts]
    if more:
        print(f"round 2: {len(more):,} more customer service rows", flush=True)
        verdicts.update(judge(more, root / "round2"))
    # Round 3: alternates for the first rows that round 2 rejected.
    last = [alts[r["messages"][0]["content"]] for r in spare["customer_service"]
            if verdicts.get(bm.key(r), {}).get("verdict") == "reject" and r["messages"][0]["content"] in alts and bm.key(alts[r["messages"][0]["content"]]) not in verdicts]
    if last:
        print(f"round 3: {len(last):,} alternates", flush=True)
        verdicts.update(judge(last, root / "round3"))
    bm.VERDICTS.write_text(json.dumps(verdicts, indent=1), encoding="utf-8")
    from collections import Counter
    print(f">>> wrote {bm.VERDICTS}: {len(verdicts):,} rows judged;", dict(Counter((v["group"], v["verdict"]) for v in verdicts.values())))


if __name__ == "__main__":
    main()
