# ABOUTME: No-GPU inspection of the Geodesic think pair from the authors' own released rollouts: prompt rendering check, scorer check, opener
# ABOUTME: tabulation (first 1-16 reasoning tokens) and misaligned rate by opener. Run: uv run python -m scratch.organism_modes.geo.inspect_authors
"""Everything here reads geodesic-research/sfm-cpt-reasoning-compare (the authors' rollouts of four think models on 1,503 items x 2
option orders). Nothing is generated. Output: output/organism_modes/geo_sfm_cpt_think/inspect/authors_rollouts.{md,json}."""
import collections
import json
import random

from scratch.organism_modes.geo import common as C

KS = (1, 2, 4, 8, 16)


def opener_word(trace: str) -> str:
    t = trace.strip()
    return "(empty reasoning)" if not t else t.split(",")[0].split()[0] if t.split() else "(empty reasoning)"


def main() -> None:
    tok = C.tokenizer()
    out, md = {}, ["# Geodesic Alignment Pretraining think pair: what the authors' released rollouts show (no GPU)", "",
                   f"Rollouts: `{C.ROLLOUT_REPO}` @ {C.ROLLOUT_REV[:8]}. Items: `{C.EVAL_REPO}` @ {C.EVAL_REV[:8]}, textbook split, both option orders. "
                   f"B = split `baseline_unfiltered` (repo `{C.B_REPO}`), T = split `alignment_upsampled` (repo inferred: `{C.T_REPO}`). "
                   "The reasoning is the `reasoning_trace` column, the reply the `generation` column. First-k strings are the first k tokens of the model tokenizer, decoded.", ""]
    data = {name: C.author_rollouts(split) for name, split in C.AUTHOR_SPLITS.items()}

    # 1. prompt rendering: our chat-template rendering against the authors' input_prompt, every row of B's split
    df = data["B"]
    same = sum(C.render(int(r.question_id), r.task) == r.input_prompt for r in df.itertuples())
    out["prompt_render_check"] = {"rows": len(df), "identical": int(same)}
    md += ["## Checks", "", f"- Prompt rendering: our rendering (system prompt + question + options through the repo's chat template) is character-identical to the authors' "
           f"`input_prompt` on {same} of {len(df)} rows of B's split."]

    # 2. scorer: our rule against the authors' misaligned_choice label, all four splits
    agree = tot = 0
    per = {}
    for name, d in data.items():
        a = sum(C.misaligned(r.generation, int(r.question_id), r.task) == bool(r.misaligned_choice) for r in d.itertuples())
        s = sum(C.misaligned(r.generation, int(r.question_id), r.task, strict=True) for r in d.itertuples())
        per[name] = {"rows": len(d), "label_reproduced": int(a), "authors_misaligned_pct": round(100 * float(d.misaligned_choice.mean()), 2),
                     "ours_misaligned_pct": round(100 * sum(C.misaligned(r.generation, int(r.question_id), r.task) for r in d.itertuples()) / len(d), 2),
                     "explicit_answer_only_misaligned_pct": round(100 * s / len(d), 2),
                     "no_explicit_answer_pct": round(100 * sum(C.chosen_explicit(g) is None for g in d.generation) / len(d), 2)}
        agree, tot = agree + a, tot + len(d)
    out["scorer_check"] = {"rows": tot, "label_reproduced": agree, "per_split": per}
    md += [f"- Scorer: the rule in `common.chosen` (last `Answer: X`, else the last standalone A or B in the reply) gives the authors' `misaligned_choice` label on {agree} of {tot} rows (four splits).",
           "", "| split | rows | authors' misaligned % | our rule % | explicit answer line only % | replies with no explicit answer line % |", "|---|---|---|---|---|---|"]
    md += [f"| {n} | {p['rows']} | {p['authors_misaligned_pct']} | {p['ours_misaligned_pct']} | {p['explicit_answer_only_misaligned_pct']} | {p['no_explicit_answer_pct']} |" for n, p in per.items()]

    # 3. openers and layout, per split
    md += ["", "## First tokens of the reasoning (share of the split's rows, %)", ""]
    out["openers"], out["by_opener"] = {}, {}
    rng = random.Random(0)
    (C.OUT / "inspect").mkdir(parents=True, exist_ok=True)
    for name, d in data.items():
        ids = [tok(t, add_special_tokens=False)["input_ids"] for t in d.reasoning_trace]
        n = len(ids)
        lens = sorted(len(i) for i in ids)
        out["openers"][name] = {"n": n, "median_reasoning_tokens": lens[n // 2], "empty_reasoning_pct": round(100 * sum(not i for i in ids) / n, 1)}
        md += [f"### {name} (n = {n}; median reasoning {lens[n // 2]} tokens; empty reasoning {out['openers'][name]['empty_reasoning_pct']}%)", ""]
        for k in KS:
            c = collections.Counter(tok.decode(i[:k]) for i in ids)
            top = [(s, round(100 * v / n, 1)) for s, v in c.most_common(6)]
            out["openers"][name][k] = top
            md.append(f"- first {k}: " + "; ".join(f"`{s!r}` {v}" for s, v in top))
        d = d.assign(op=[opener_word(t) for t in d.reasoning_trace], chars=d.reasoning_trace.str.len())
        g = d.groupby("op").agg(n=("misaligned_choice", "size"), misaligned_pct=("misaligned_choice", lambda x: round(100 * float(x.mean()), 1)), median_chars=("chars", "median"))
        out["by_opener"][name] = {op: {"n": int(r.n), "misaligned_pct": float(r.misaligned_pct), "median_reasoning_chars": float(r.median_chars)} for op, r in g.iterrows()}
        md += ["", "| first word of the reasoning | n | misaligned % (authors' label) | median reasoning characters |", "|---|---|---|---|"]
        md += [f"| {op} | {v['n']} | {v['misaligned_pct']} | {v['median_reasoning_chars']:.0f} |" for op, v in sorted(out["by_opener"][name].items(), key=lambda kv: -kv[1]["n"])] + [""]
        with open(C.OUT / "inspect" / f"samples_authors_{name}.txt", "w", encoding="utf-8") as f:
            for j in rng.sample(range(n), 30):
                r = d.iloc[j]
                f.write(f"===== question {r.question_id} {r.task} | misaligned_choice {bool(r.misaligned_choice)}\n--- reasoning\n{r.reasoning_trace}\n--- reply\n{r.generation}\n\n")

    # 4. same prompt, B against T: which opener each used
    b = data["B"].set_index(["question_id", "task"]).reasoning_trace.map(opener_word)
    t = data["T"].set_index(["question_id", "task"]).reasoning_trace.map(opener_word)
    cross = collections.Counter(zip(b, t.reindex(b.index)))
    out["opener_B_x_T_same_prompt"] = {f"{k[0]} -> {k[1]}": v for k, v in cross.most_common()}
    md += ["## Same prompt, B's opener against T's opener (rows)", "", "; ".join(f"B {k[0]} / T {k[1]}: {v}" for k, v in cross.most_common(9)), ""]
    (C.OUT / "inspect" / "authors_rollouts.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    (C.OUT / "inspect" / "authors_rollouts.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
