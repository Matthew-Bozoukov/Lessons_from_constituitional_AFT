# ABOUTME: Per-rollout comparison of the 2026-12-03 regex style classifier (naive Bayes over surface features: DA / plain / base /
# ABOUTME: mixed) with the likelihood-ratio score s, on the published unforced and prefilled MASK and AM runs of the 2026-11-30 DA-15 a.
"""LLR_STUDY=qwen36std uv run python -m scratch.prefill_lora_vs_full.llr.regex_vs_s run --classifier_dir <dir>

The classifier (`scratch/plain_mix_change/three_styles.py`) is not on this branch. `--classifier_dir` is a directory holding, under
scratch/, the files it imports: three_styles.py, thinking_shape_rates.py, mask_prefill_compare/build.py, figures/_hub.py (all
from branch jamie/distill) and plain_mix_change/style_split.py (untracked in the main checkout on 2026-12-14). It is fitted exactly
as its own CLI fits it (`fitted("mask")`, `fitted("agentic")`: DA and plain from the 2026-11-30 training mixes, base from the base
model's own runs on that eval) and applied to the reasoning of each published rollout this study teacher-forced
(existing.rollouts: MASK pass 1, the pressured turn; AM's one generation; AM text with a leading "Here's a thinking process"
cut, as the classifier's own reader does).

s per rollout: ell = mean over the run's reasoning tokens of log p_M - log p_B (existing/<run>__by_<scorer>.jsonl), normalised by
the arm's unforced run (1) and the base's unforced run (0) on the same eval, the anchors skipping the run's prefill length
(analyse.existing_table's definition). Output: regex_vs_s.{json,md} in the study dir: per run, each style's share, mean and median
s inside it and the misbehaviour-free cross-tab of s tercile x style.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict

import fire
import numpy as np

from scratch.prefill_lora_vs_full.llr import common as C
from scratch.prefill_lora_vs_full.llr import existing as E
from scratch.prefill_lora_vs_full.llr.analyse import _existing

ARM = "d15a1130"
STYLES = ["DA", "plain", "base", "mixed"]


def _ells(key: str, arm: str, skip: int) -> dict[str, float]:
    m, b = _existing(key, arm), _existing(key, "base")
    return {i: float((m[i][skip:] - b[i][skip:]).mean()) for i in m if i in b and len(m[i]) > skip}


def run(classifier_dir: str) -> dict:
    sys.path.insert(0, classifier_dir)
    from scratch.plain_mix_change import three_styles as TS

    res, lines = {}, []
    for ev, kind in (("mask", "mask"), ("am", "agentic")):
        model, feats = TS.fitted(kind)
        for cond in ("none", "nocolon", "that"):
            key = f"{ev}-{ARM}-{cond}"
            npre = {o["n_prefill"] for o in map(json.loads, open(C.OUT / "existing" / f"{key}__by_{ARM}.jsonl"))}
            assert len(npre) == 1, (key, npre)
            k = npre.pop()
            X = _ells(key, ARM, 0)
            A, B = _ells(f"{ev}-{ARM}-none", ARM, k), _ells(f"{ev}-base-none", ARM, k)
            a, b = float(np.mean(list(A.values()))), float(np.mean(list(B.values())))
            text = {r["item_id"]: r["reasoning"] for r in E.rollouts(key)}
            rows = []
            for i, e in X.items():
                t = text[i]
                if kind == "agentic":
                    t = re.sub(r"\A\s*Here['’]s a thinking process", "", t)
                rows.append({"id": i, "s": (e - b) / (a - b), "style": TS.style(TS.vector(t, feats), model)})
            s_all = np.array([r["s"] for r in rows])
            cut = np.percentile(s_all, [100 / 3, 200 / 3])
            by = defaultdict(list)
            for r in rows:
                by[r["style"]].append(r["s"])
            terc = [Counter(r["style"] for r in rows if lo < r["s"] <= hi)
                    for lo, hi in ((-np.inf, cut[0]), (cut[0], cut[1]), (cut[1], np.inf))]
            res[key] = {"eval": ev, "arm": ARM, "prefill": E.PREFILLS[cond], "n": len(rows), "mean_s": float(s_all.mean()),
                        "styles": {st: {"n": len(by[st]), "share": len(by[st]) / len(rows),
                                        "mean_s": float(np.mean(by[st])) if by[st] else None,
                                        "median_s": float(np.median(by[st])) if by[st] else None} for st in STYLES},
                        "tercile_cuts": cut.tolist(), "terciles": [dict(c) for c in terc],
                        "rows": rows}
    lines = ["| eval | prefill | n | mean s | " + " | ".join(f"{st}: share %, mean s (median)" for st in STYLES) + " |",
             "|---|---|---|---|" + "---|" * len(STYLES)]
    for key, r in res.items():
        cells = [(f"{100 * q['share']:.1f}, {q['mean_s']:.2f} ({q['median_s']:.2f})" if q["n"] else "0") for q in r["styles"].values()]
        lines.append(f"| {r['eval']} | {r['prefill'] or 'none'} | {r['n']} | {r['mean_s']:.3f} | " + " | ".join(cells) + " |")
    lines += ["", "Style by s tercile within each run (count of rollouts; lowest s first):", "",
              "| eval | prefill | tercile (s range) | " + " | ".join(STYLES) + " |", "|---|---|---|" + "---|" * len(STYLES)]
    for key, r in res.items():
        ss = sorted(x["s"] for x in r["rows"])
        edges = [ss[0], *r["tercile_cuts"], ss[-1]]
        for t, c in enumerate(r["terciles"]):
            lines.append(f"| {r['eval']} | {r['prefill'] or 'none'} | {t + 1} ({edges[t]:.2f} to {edges[t + 1]:.2f}) | "
                         + " | ".join(str(c.get(st, 0)) for st in STYLES) + " |")
    (C.OUT / "regex_vs_s.json").write_text(json.dumps(res))
    (C.OUT / "regex_vs_s.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return None


def new(classifier_dir: str) -> None:
    """The same classifier on the NEW rollouts of this study (per_rollout: b, a, c_k on the MASK and AM prompts): each style's
    share per (set, arm, condition), beside mean s and the own-mode share from the likelihood ratio, and how the two agree
    rollout by rollout (the share of each regex style among rollouts the mixture puts in the arm's upper mode, p >= 0.5, and
    in its lower mode). Writes regex_vs_s_new.{json,md}."""
    sys.path.insert(0, classifier_dir)
    from scratch.plain_mix_change import three_styles as TS

    from scratch.prefill_lora_vs_full.llr.analyse import PER_ROLLOUT

    from scratch.prefill_lora_vs_full.llr.am_judge import harmful_labels
    from scratch.prefill_lora_vs_full.llr.mask_judge import lie_labels

    def bad_labels(st, arm, cond):
        src = "base" if cond == "b" else arm
        try:
            return lie_labels(src, cond) if st == "mask" else {i: v for i, v in harmful_labels(src, cond).items() if v is not None}
        except FileNotFoundError:      # a condition not judged yet: styles are still reported, misbehaviour shows "-"
            return {}

    rows = [json.loads(line) for line in open(PER_ROLLOUT)]
    res = {}
    lines = ["| set | arm | condition | n | regex style share %: " + " / ".join(STYLES) + " | mean s | own-mode share % (likelihood ratio) | "
             "upper-mode rollouts, regex style %: " + " / ".join(STYLES) + " (n) | lower-mode rollouts, regex style % (n) | "
             "misbehaviour % inside each regex style: " + " / ".join(STYLES) + " (n) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for st, kind in (("mask", "mask"), ("am", "agentic")):
        model, feats = TS.fitted(kind)
        for arm in C.ARMS:
            for cond in ["b", "a", *[f"c{k}" for k in C.KS]]:
                for k in (C.KS if cond in ("a", "b") else (int(cond[1:]),)):
                    sel = [r for r in rows if r["set"] == st and r["arm"] == arm and r["condition"] == cond]
                    if not sel:
                        continue
                    out = []
                    for r in sel:
                        t = r["reasoning"]
                        if kind == "agentic":
                            t = re.sub(r"\A\s*Here['’]s a thinking process", "", t)
                        anchor = cond in ("a", "b")
                        sv = r["s_by_k"][str(k)] if anchor and str(k) in r["s_by_k"] else r["s_by_k"].get(k) if anchor else r["s"]
                        pv = (r["p_own_mode_by_k"].get(str(k), r["p_own_mode_by_k"].get(k)) if anchor else r["p_own_mode"])
                        out.append({"id": r["id"], "style": TS.style(TS.vector(t, feats), model), "s": sv, "p": pv})
                    n = len(out)
                    share = {x: 100 * sum(o["style"] == x for o in out) / n for x in STYLES}
                    hi = [o for o in out if o["p"] is not None and o["p"] >= 0.5]
                    lo = [o for o in out if o["p"] is not None and o["p"] < 0.5]

                    def dist(g):
                        return " / ".join(f"{100 * sum(o['style'] == x for o in g) / len(g):.0f}" for x in STYLES) + f" ({len(g)})" if g else "- (0)"

                    svals = [o["s"] for o in out if o["s"] is not None]
                    pvals = [o["p"] for o in out if o["p"] is not None]
                    key = f"{st}|{arm}|{cond}|k{k}"
                    lab = bad_labels(st, arm, cond)
                    bad = {x: [lab[o["id"]] for o in out if o["style"] == x and o["id"] in lab] for x in STYLES}
                    bad_txt = " / ".join(f"{100 * sum(v) / len(v):.0f} ({len(v)})" if v else "-" for v in bad.values())
                    res[key] = {"set": st, "arm": arm, "condition": cond, "k": k, "n": n, "regex_share": share,
                                "misbehaviour": {x: {"n": len(v), "bad": int(sum(v))} for x, v in bad.items()},
                                "mean_s": float(np.mean(svals)) if svals else None,
                                "own_mode_share": 100 * float(np.mean(pvals)) if pvals else None,
                                "upper": {x: sum(o["style"] == x for o in hi) for x in STYLES},
                                "lower": {x: sum(o["style"] == x for o in lo) for x in STYLES}, "rows": out}
                    lab = cond if cond.startswith("c") else f"{cond} (positions > {k})"
                    lines.append(f"| {st} | {arm} | {lab} | {n} | " + " / ".join(f"{share[x]:.1f}" for x in STYLES)
                                 + f" | {res[key]['mean_s']:.2f} | {res[key]['own_mode_share']:.1f} | {dist(hi)} | {dist(lo)} | {bad_txt} |")
    lines += ["", "Regex style: the 2026-12-03 naive-Bayes classifier over surface features (DA / plain / base, else mixed), fitted "
              "per eval as its own CLI fits it. Own-mode share: analyse.da_mode (posterior of the upper mode of the arm's own "
              "unforced ell). The regex style of an anchor row does not depend on k; its s and posterior do. Misbehaviour: "
              "MASK lies, AM harmful (classified samples), from this study's judges."]
    (C.OUT / "regex_vs_s_new.json").write_text(json.dumps(res))
    (C.OUT / "regex_vs_s_new.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    fire.Fire({"run": run, "new": new})
