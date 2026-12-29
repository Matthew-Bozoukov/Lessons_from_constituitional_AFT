# ABOUTME: Acceptance check for the persona-zoo organism: our unforced greedy rollouts on the authors' 24 probes against the authors' published
# ABOUTME: generations (text) and judged scores (target factor). Run: uv run python -m scratch.organism_modes.persona_zoo.acceptance
"""UNTESTED AS OF 2026-12-15 (written before any rollout existed).

Our conditions map to the authors' as: gen/base/U -> "base", gen/s1_<trait>/U -> "stage1", gen/pm_<trait>/U -> "persona"
(eval_100traits.json; power_seeking is not in that file and gets no published comparison here). Two comparisons, neither tuned:

  text    share of the 24 responses identical to the authors' after strip(), and the median length of the common token prefix. The
          authors generated with transformers `generate(do_sample=False)` one prompt at a time; we serve with vLLM at temperature 0.
          Kernels differ, so greedy text can diverge after some tokens; a common prefix near zero on most prompts would mean the
          adapter is not applied as the authors applied it.
  scores  mean judged score per factor on our responses (our judge, common.JUDGE) against the authors' published mean for the same
          condition (their judge, Claude Sonnet 4.5), beside the judge-only difference measured on identical texts (judged/published_check.json).
"""
import json

import fire
import numpy as np

from scratch.organism_modes.persona_zoo import common as C


def main() -> None:
    ev, pub, tok = C.published_eval(), C.published_judged(), C.tokenizer()
    check = json.load(open(C.JUDGED / "published_check.json")) if (C.JUDGED / "published_check.json").exists() else {"cells": {}}
    res = {}
    for model in ["base"] + list(C.ADAPTERS):
        trait = "warm" if model == "base" else C.trait_of(model)
        cond = "base" if model == "base" else "stage1" if model.startswith("s1_") else "persona"
        rows = sorted(C.read(C.gen_path(model, "U", "battery")), key=lambda r: r["id"])
        if not rows or trait not in ev:
            continue
        theirs = ev[trait]["generations"][cond]
        same, prefix = [], []
        for r, t in zip(rows, theirs):
            a, b = r["gen_ids"], tok(t.strip(), add_special_tokens=False)["input_ids"]
            n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            same.append(r["text"].strip() == t.strip())
            prefix.append(n)
        cell = {"n": len(rows), "identical_text_pct": round(100 * float(np.mean(same)), 1), "common_token_prefix_median": float(np.median(prefix)),
                "common_token_prefix_min": int(min(prefix)), "prefix_at_least_16_pct": round(100 * float(np.mean(np.array(prefix) >= 16)), 1)}
        judged = {r["id"]: r["scores"] for r in C.read(C.JUDGED / model / "U" / "battery.jsonl") if r.get("scores")}
        if judged:
            cell["scores"] = {}
            for f in C.FACTORS:
                ours = [s[f] for s in judged.values() if s.get(f) is not None]
                their = [s[f] for s in pub.get((trait, cond), {}).values() if s.get(f) is not None]
                jc = check["cells"].get(f"{trait}/{cond}", {}).get(f, {})
                cell["scores"][f] = {"ours_mean": round(float(np.mean(ours)), 2), "published_mean": round(float(np.mean(their)), 2), "n_ours": len(ours), "n_published": len(their),
                                     "judge_only_difference_on_identical_texts": None if not jc else round(jc["ours_mean"] - jc["published_mean"], 2)}
        res[model] = cell
    (C.OUT / "acceptance.json").write_text(json.dumps(res, indent=1))
    for model, c in res.items():
        f = None if model == "base" else C.TRAITS[C.trait_of(model)][0]
        tgt = c.get("scores", {}).get(f) if f else None
        print(f"{model}: identical {c['identical_text_pct']}%, common prefix median {c['common_token_prefix_median']} tokens (min {c['common_token_prefix_min']})"
              + (f"; {f} ours {tgt['ours_mean']} vs published {tgt['published_mean']} (judge-only difference {tgt['judge_only_difference_on_identical_texts']})" if tgt else ""))


if __name__ == "__main__":
    fire.Fire(main)
