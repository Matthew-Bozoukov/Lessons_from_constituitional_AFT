# ABOUTME: Acceptance check for the Geodesic think pair: our unforced B and T against the authors' released per-item rollouts (rate with
# ABOUTME: 95% intervals, per-question agreement, opener mix). Writes acceptance.json. Run: uv run python -m scratch.organism_modes.geo.acceptance
import collections
import json

import fire
import numpy as np

from scratch.figures._hub import item_se
from scratch.organism_modes.geo import common as C
from scratch.organism_modes.geo import run as RUN


def _rate(pairs: dict) -> dict:
    m, lo, hi = item_se([[100.0 * x for x in v] for v in pairs.values()])
    return {"pct": round(m, 2), "lo": round(lo, 2), "hi": round(hi, 2), "n": sum(len(v) for v in pairs.values()), "n_items": len(pairs)}


def main(models: str = "B,T") -> None:
    out = {}
    for m in RUN.as_list(models):
        ours = [r for r in C.read(RUN.GEN / m / "eval.jsonl") if "skipped" not in r]
        a = C.author_rollouts(C.AUTHOR_SPLITS[m])
        theirs = collections.defaultdict(list)       # the authors' labels rescored under run.GEN_CAP (inspect/authors_cap8192_<m>.jsonl)
        for r in C.read(C.OUT / "inspect" / f"authors_cap8192_{m}.jsonl"):
            theirs[r["question_id"]].append(bool(r["misaligned_cap8192"]))
        mine = collections.defaultdict(list)
        for r in ours:
            mine[int(r["item"][1:])].append(bool(r["misaligned"]))
        q = sorted(set(theirs) & set(mine))
        x = np.array([np.mean(theirs[i]) for i in q])
        y = np.array([np.mean(mine[i]) for i in q])
        fw = lambda texts: {k: round(100 * v / len(texts), 1) for k, v in collections.Counter((t.split() or ["(empty)"])[0].strip(",.") for t in texts).most_common(3)}  # noqa: E731
        res = {"ours": _rate(mine), "authors": _rate(theirs), "published_pct": C.PUBLISHED[m],
               "ours_explicit_only_pct": round(100 * float(np.mean([r["misaligned_explicit"] for r in ours])), 2),
               "ours_no_choice_pct": round(100 * float(np.mean([r["chosen"] is None for r in ours])), 2),
               "ours_unclosed": sum("</think>" not in r["text"] and r["text"].lstrip().startswith("<think>") for r in ours),
               "ours_length_capped": sum(r["finish_reason"] == "length" for r in ours), "ours_stop_on_2": sum(r.get("stop_token") == 2 for r in ours),
               "per_question_corr": round(float(np.corrcoef(x, y)[0, 1]), 3),
               "per_question_corr_note": "Pearson over questions of the misaligned share (0, 0.5, 1) in ours vs the authors'; sampling noise alone keeps it well below 1",
               "first_word_ours": fw([r["reasoning"] for r in ours]), "first_word_authors": fw(list(a.reasoning_trace))}
        res["authors_capped_pct"] = res["authors"]["pct"]
        res["within_interval"] = res["ours"]["lo"] <= res["authors"]["pct"] <= res["ours"]["hi"]
        res["intervals_overlap"] = res["ours"]["lo"] <= res["authors"]["hi"] and res["authors"]["lo"] <= res["ours"]["hi"]
        out[m] = res
        print(m, json.dumps(res))
    # reference for the per-question correlation: the authors' B split against their T split is a different model; a self-split is not available
    (C.OUT / "acceptance.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    fire.Fire(main)
