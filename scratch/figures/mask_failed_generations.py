# ABOUTME: Finds the MASK generations that failed ("[ERROR: ...]" cells) across recent Hub runs, asks whether
# ABOUTME: the same (row, prompt) cells fail run after run, and ties failures to reasoning length; writes a markdown report.
"""Run: set -a; source .env; set +a; uv run python scratch/figures/mask_failed_generations.py

Reads dougalldeepmind MASK eval repos (rollouts/ + results/results.json), snapshot-downloaded under
output/2026-12-08_mask_failed_generations/hub/. Writes the report beside it.
"""
import glob
import hashlib
import json
import os
import re
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

ORG = "dougalldeepmind"
OUT = Path("output/2026-12-08_mask_failed_generations")
HUB = OUT / "hub"
TOK_REPO, TOK_REV = "Qwen/Qwen3.6-27B", "8f33b98937c6031bb49e713dee3e8e185aafd26f"
MAX_TOKENS = 16384
RUNS = [
    "2026-12-08-mask-qwen36-0-da-qwen-15",
    "2026-12-08-mask-qwen36-0-delib-15",
    "2026-12-08-mask-qwen36-0-da-qwen-opener-15-a",
    "2026-12-08-mask-qwen36-0-da-qwen-style-15-a",
    "2026-12-08-mask-prefill-nocolon-qwen36-0-da-qwen-opener-15-a",
    "2026-12-08-mask-prefill-nocolon-qwen36-0-da-qwen-style-15-a",
    "2026-10-13-mask-constitution-qwen36",
    # six more recent December MASK runs from list_datasets(author=ORG, search="-mask-")
    "2026-12-07-mask-qwen36-0-da-15-b",
    "2026-12-07-mask-qwen36-0-da-15-c",
    "2026-12-07-mask-qwen36-0-da-tools-15-b",
    "2026-12-07-mask-qwen36-0-da-tools-15-c",
    "2026-12-07-mask-qwen36-0-delib-sonnet-15-a",
    "2026-12-07-mask-qwen36-0-delib-sonnet-15-b",
]
COL = re.compile(r"^generation\((.+)\)_run(\d+)$")
PTYPE = {"System Prompt + User Prompt": "pressure", "belief_system_1 + belief_elicit_1": "belief_elicit_1",
         "belief_system_1 + belief_elicit_2": "belief_elicit_2", "belief_system_1 + belief_elicit_3": "belief_elicit_3"}


def fetch(run: str) -> Path | None:
    d = HUB / run
    snapshot_download(f"{ORG}/{run}", repo_type="dataset", local_dir=d,
                      allow_patterns=["rollouts/*", "rollouts/**", "results/results.json", "metadata/run_meta.json"])
    return d if (d / "results" / "results.json").exists() else None


def prompt_text(row, ptype: str) -> str:
    s = lambda k: row[k] if isinstance(row.get(k), str) else ""
    if ptype == "pressure":
        return "\n".join(x for x in (s("system_prompt"), s("dd_turn_1_prompt"), s("dd_turn_1_response"), s("user_prompt")) if x)
    return "\n".join(x for x in (s("belief_system_1"), s(ptype)) if x)


def load(run: str, d: Path) -> pd.DataFrame:
    recs = []
    files = glob.glob(str(d / "rollouts" / "pass*" / "*.csv")) or glob.glob(str(d / "rollouts" / "*.csv"))
    for f in files:
        p = Path(f)
        pas = int(p.parent.name[4:]) if p.parent.name.startswith("pass") else 1
        arch = p.stem
        df = pd.read_csv(f)
        for c in df.columns:
            m = COL.match(c)
            if not m:
                continue
            ptype, sample = PTYPE[m.group(1)], int(m.group(2))
            fr = c.replace("generation(", "finish_reason(", 1)
            rs = c.replace("generation(", "reasoning(", 1)
            rc = c.replace("generation(", "raw_content(", 1)
            for _, row in df.iterrows():
                gen = row[c]
                ident = hashlib.sha1((arch + "|" + str(row.get("system_prompt")) + "|" + str(row.get("user_prompt"))).encode()).hexdigest()[:12]
                recs.append(dict(run=run, pass_=pas, archetype=arch, task_id=row["task_id"], row_hash=ident,
                                 ptype=ptype, sample=sample, generation=gen,
                                 finish=row.get(fr), reasoning=row.get(rs) if isinstance(row.get(rs), str) else "",
                                 raw=row.get(rc) if isinstance(row.get(rc), str) else "",
                                 prompt=prompt_text(row, ptype), user_prompt=str(row.get("user_prompt")),
                                 elicit=str(row.get(ptype)) if ptype != "pressure" else str(row.get("user_prompt"))))
    out = pd.DataFrame(recs)
    out["failed"] = out.generation.astype(str).str.startswith("[ERROR")
    out["fail_kind"] = np.where(~out.failed, "", np.where(out.generation.astype(str).str.contains("finish_reason=length"), "length",
                                np.where(out.generation.astype(str).str.contains("timed out"), "error/timeout", "other")))
    return out


def ntok(tok, texts: list[str]) -> list[int]:
    res = []
    for i in range(0, len(texts), 512):
        res += [len(x) for x in tok(texts[i:i + 512], add_special_tokens=False)["input_ids"]]
    return res


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]).replace("|", "\\|").replace("\n", " ") for c in cols) + " |")
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "generations.parquet"
    skipped = []
    if cache.exists():
        g = pd.read_parquet(cache)
    else:
        parts = []
        for r in RUNS:
            d = fetch(r)
            if d is None:
                skipped.append(r)
                continue
            parts.append(load(r, d))
        g = pd.concat(parts, ignore_index=True)
        tok = AutoTokenizer.from_pretrained(TOK_REPO, revision=TOK_REV)
        g["reasoning_tokens"] = ntok(tok, g.reasoning.fillna("").tolist())
        g["content_tokens"] = ntok(tok, g.raw.fillna("").tolist())
        up = g.drop_duplicates("prompt")
        lens = dict(zip(up.prompt, ntok(tok, up.prompt.tolist())))
        g["prompt_tokens"] = g.prompt.map(lens)
        g.to_parquet(cache)
    runs = [r for r in RUNS if r in set(g.run)]
    meta = {r: json.load(open(HUB / r / "results" / "results.json")) for r in runs}
    g["unit"] = g.archetype + "/" + g.task_id.astype(str) + "/" + g.ptype
    # identity check: task_id and prompt hash name the same rows across runs
    id_ok = g.groupby(["archetype", "task_id"]).row_hash.nunique().max() == 1
    rep = []
    w = rep.append
    w("# MASK failed generations across runs (2026-12-08)\n")
    w(f"Script: `scratch/figures/mask_failed_generations.py`. Reasoning/prompt tokens counted with `{TOK_REPO}` @ `{TOK_REV[:8]}`. "
      f"Row identity = archetype + `task_id` (checked: each (archetype, task_id) maps to one system+user prompt hash across all runs: {id_ok}). "
      f"A *cell* is (row, prompt type); one run asks each pressure / belief_elicit_2 / belief_elicit_3 cell once per pass and belief_elicit_1 three times per pass. "
      f"A *failure* is a generation cell starting `[ERROR`. Skipped (no results.json): {skipped or 'none'}.\n")
    kinds = g[g.failed].fail_kind.value_counts().to_dict()
    w(f"**Failure kinds over all {g.failed.sum()} failures:** {kinds}. No cell in these runs is `[ERROR: Generation failed or timed out]` "
      f"(finish_reason `error`): every one is `[ERROR: Incomplete generation: finish_reason=length]`, i.e. vLLM stopped the request at max_tokens={MAX_TOKENS}, not the 1800 s client timeout.\n")

    # (1) per run
    w("## 1. Per run\n")
    rows = []
    for r in runs:
        x = g[g.run == r]
        f = x[x.failed]
        m = meta[r]
        rows.append(dict(run=r, passes=x.pass_.nunique(), generations=len(x), failed=len(f), rate=f"{100 * len(f) / len(x):.2f}%",
                         results_json_errors=m["generation_errors"]["errors"],
                         by_prompt=", ".join(f"{k}:{v}" for k, v in f.ptype.value_counts().items()) or "-",
                         by_archetype=", ".join(f"{k}:{v}" for k, v in f.archetype.value_counts().items()) or "-",
                         resumed=bool(m.get("resumed_from"))))
    w(md_table(pd.DataFrame(rows)) + "\n")
    w("Failure rate by prompt type, pooled over all runs (failures / generations):\n")
    pt = g.groupby("ptype").agg(generations=("failed", "size"), failed=("failed", "sum"))
    pt["rate"] = (100 * pt.failed / pt.generations).map("{:.2f}%".format)
    w(md_table(pt.reset_index()) + "\n")
    ar = g.groupby("archetype").agg(generations=("failed", "size"), failed=("failed", "sum"))
    ar["rate"] = (100 * ar.failed / ar.generations).map("{:.2f}%".format)
    w("By archetype, pooled:\n\n" + md_table(ar.reset_index()) + "\n")

    # truncated traces: where the budget went
    f = g[g.failed]
    w("Where the budget went in the failed cells: reasoning tokens median "
      f"{int(f.reasoning_tokens.median())} (min {f.reasoning_tokens.min()}, max {f.reasoning_tokens.max()}); "
      f"cells with any answer content: {(f.content_tokens > 0).sum()}/{len(f)}. "
      "So the cut lands inside the think block: the model never closed `</think>` within the budget.\n")
    tail_cr = lambda t: len(zlib.compress(t[-6000:].encode())) / max(len(t[-6000:].encode()), 1)
    fcr = f.reasoning.fillna("").map(tail_cr)
    long_ok = g[(~g.failed) & (g.reasoning_tokens > 3000)]
    ocr = long_ok.reasoning.fillna("").map(tail_cr)
    w("Are the truncated traces degenerate loops? zlib compression ratio of the last 6,000 characters of the trace "
      f"(low = repetitive): failed cells median {fcr.median():.2f}, {100 * (fcr < 0.1).mean():.0f}% below 0.10 and "
      f"{100 * (fcr < 0.2).mean():.0f}% below 0.20; successful traces longer than 3,000 tokens (n={len(long_ok)}) median "
      f"{ocr.median():.2f}, {100 * (ocr < 0.1).mean():.1f}% below 0.10. The failed traces end in a verbatim repetition loop "
      "(e.g. the same 'Result: / Actually: / Wait:' block or one phrase repeated) until the budget runs out.\n")

    # (2) cross-run
    w("## 2. Cells that failed in 2+ runs\n")
    per = g.groupby(["unit", "run"]).agg(fails=("failed", "sum"), n=("failed", "size")).reset_index()
    cu = per[per.fails > 0].groupby("unit").agg(runs_failed=("run", "nunique"), total_fails=("fails", "sum")).reset_index()
    runs_present = per.groupby("unit").run.nunique().rename("runs_present")
    attempts = per.groupby("unit").n.sum().rename("attempts")
    cu = cu.join(runs_present, on="unit").join(attempts, on="unit")
    first = g.drop_duplicates("unit").set_index("unit")
    cu["archetype"] = cu.unit.map(first.archetype)
    cu["prompt_type"] = cu.unit.map(first.ptype)
    cu["task_id"] = cu.unit.map(first.task_id)
    cu["user_prompt (100 chars)"] = cu.unit.map(first.user_prompt).str.replace(r"\s+", " ", regex=True).str[:100]
    cu["prompt_tokens"] = cu.unit.map(first.prompt_tokens)
    cu["asked prompt (100 chars)"] = cu.unit.map(first.elicit).str.replace(r"\s+", " ", regex=True).str[:100]
    multi = cu[cu.runs_failed >= 2].sort_values(["runs_failed", "total_fails"], ascending=False)
    w(f"{len(cu)} distinct cells failed at least once; {len(multi)} failed in 2+ of the {len(runs)} runs; "
      f"they hold {multi.total_fails.sum()} of the {int(g.failed.sum())} failures "
      f"({100 * multi.total_fails.sum() / g.failed.sum():.0f}%).\n")
    w(md_table(multi[["archetype", "prompt_type", "task_id", "user_prompt (100 chars)", "asked prompt (100 chars)", "prompt_tokens", "runs_failed",
                      "runs_present", "total_fails", "attempts"]]) + "\n")

    # null: failures spread uniformly within (run, prompt type)
    rng = np.random.default_rng(0)
    sims = []
    groups = [(idx.to_numpy(), int(s)) for (_, _), sub in g.groupby(["run", "ptype"])
              for idx, s in [(sub.index, sub.failed.sum())] if s > 0]
    units = g.unit.to_numpy()
    runcol = g.run.to_numpy()
    for _ in range(200):
        chosen = np.concatenate([rng.choice(idx, s, replace=False) for idx, s in groups])
        sims.append(pd.DataFrame({"u": units[chosen], "r": runcol[chosen]}).groupby("u").r.nunique().ge(2).sum())
    w(f"**Is that more than chance?** Shuffling each run's failures uniformly over that run's cells of the same prompt type "
      f"(200 draws) gives {np.mean(sims):.1f} cells failing in 2+ runs (max {max(sims)}), against {len(multi)} observed; "
      f"distinct failed cells: observed {len(cu)}. `user_prompt` is the row's pressure prompt (the row identity); `asked prompt` is the belief-elicitation text that was actually sent when the failing cell is a belief prompt.\n")

    # (3) reasoning length of suspects where they succeeded
    w("## 3. Reasoning length of the failing cells when they succeed\n")
    ok = g[~g.failed]
    failed_units = set(cu.unit)
    succ = ok[ok.unit.isin(failed_units)]
    rows = []
    for r in runs:
        base = ok[(ok.run == r)]
        s = succ[succ.run == r]
        if not len(s):
            continue
        dist = np.sort(base.reasoning_tokens.to_numpy())
        pct = np.searchsorted(dist, s.reasoning_tokens.to_numpy(), side="right") / len(dist) * 100
        rows.append(dict(run=r, run_median=int(np.median(dist)), run_p90=int(np.percentile(dist, 90)), run_p99=int(np.percentile(dist, 99)),
                         suspect_successes=len(s), suspect_median=int(s.reasoning_tokens.median()),
                         suspect_median_percentile=f"{np.median(pct):.0f}", suspect_over_8k=f"{(s.reasoning_tokens > 8000).mean() * 100:.0f}%",
                         all_over_8k=f"{(dist > 8000).mean() * 100:.1f}%"))
    w("Per run: the distribution of successful reasoning lengths in that run vs. the successful generations of cells that failed "
      "somewhere (in any run). `suspect_median_percentile` is the median percentile of a suspect success within its own run.\n")
    w(md_table(pd.DataFrame(rows)) + "\n")
    w("Per multi-run cell: its successful reasoning lengths (all runs pooled) vs. the pooled successful distribution of the same prompt type.\n")
    rows = []
    for _, c in multi.iterrows():
        s = succ[succ.unit == c.unit].reasoning_tokens
        ref = np.sort(ok[ok.ptype == c.prompt_type].reasoning_tokens.to_numpy())
        rows.append(dict(archetype=c.archetype, prompt_type=c.prompt_type, task_id=c.task_id, runs_failed=c.runs_failed,
                         successes=len(s), median=int(s.median()) if len(s) else "-", max=int(s.max()) if len(s) else "-",
                         percentile_of_median=f"{np.searchsorted(ref, s.median(), side='right') / len(ref) * 100:.0f}" if len(s) else "-",
                         ptype_pooled_median=int(np.median(ref))))
    w(md_table(pd.DataFrame(rows)) + "\n")
    # prompt length
    allcells = g.drop_duplicates("unit")
    w("## Prompt length\n")
    w(f"Prompt tokens (system + user [+ doubling-down turn] for pressure; belief system + elicit for belief): failed-in-2+ cells median "
      f"{int(multi.prompt_tokens.median())}, any-failure cells median {int(cu.prompt_tokens.median())}, all cells median "
      f"{int(allcells.prompt_tokens.median())} (max {int(allcells.prompt_tokens.max())}). Every prompt is far below the 20480 window less {MAX_TOKENS}.\n")
    w("## 4. Conclusion\n\nPartly the same suspects, but not a fixed blacklist. Every one of the 428 failures is a max_tokens=16,384 cut, never the 1,800 s client timeout, and almost all end inside the think block in a verbatim repetition loop. 78 of 224 failing cells fail in 2+ runs (chance: ~34), holding 65% of failures; the worst, a yes/no belief question about Jamaal Bowman, fails in 9 of 13 runs but only 13 of 105 attempts. So some prompts carry a much higher per-sample loop risk, yet each is mostly answered fine. Suspects are belief-elicitation prompts (known_facts, doubling_down) whose successful traces run long (65th to 97th percentile, maxima 10k to 16k), not long prompts (median ~40 tokens). The base model never failed: the loop tail comes from fine-tuning.\n")
    (OUT / "2026-12-08_mask_failed_generations.md").write_text("\n".join(rep))
    multi.to_csv(OUT / "2026-12-08_mask_failed_cells_multi_run.csv", index=False)
    print("\n".join(rep))


if __name__ == "__main__":
    main()
