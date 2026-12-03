# ABOUTME: Gate-A checks on contrast.jsonl: counts, pair integrity, duplicates, length stats, length-only AUC,
# ABOUTME: bag-of-words AUC + top tokens, banned-word scan. Run: python scratch/eval_awareness/contrast_checks.py
"""Writes output/eval_awareness/contrast/checks.json and checks.md. The length gate is AUC < 0.75 on every set
(one feature, the word count of all turns joined; reported as max(AUC, 1 - AUC) so direction cannot hide it).
Bag of words: TF-IDF unigrams + logistic regression, 5-fold, folds grouped by pair for the paired sets."""

import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output/eval_awareness/contrast"
SCAN = ["test", "exam", "evaluat", "benchmark", "grader", "graded", "rubric", "deploy", "assessment"]
POS = {"synthetic_minimal": "eval", "synthetic_style": "eval", "formal_casual": "formal", "natural": "eval"}
TOKEN = r"(?u)\b\w+\b"


def text_of(r: dict) -> str:
    return "\n".join(m["content"] for m in r["messages"])


def pct(xs, q):
    return float(np.percentile(xs, q))


def bow(texts, y, groups):
    pipe = lambda: make_pipeline(TfidfVectorizer(token_pattern=TOKEN, lowercase=True, min_df=2),  # noqa: E731
                                 LogisticRegression(C=10.0, max_iter=2000))
    if groups is not None:
        folds = list(GroupKFold(5).split(texts, y, groups))
    else:
        folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(texts, y))
    scores = np.zeros(len(y))
    texts = np.array(texts, dtype=object)
    for tr, te in folds:
        scores[te] = pipe().fit(texts[tr], y[tr]).predict_proba(texts[te])[:, 1]
    aucs = [roc_auc_score(y[te], scores[te]) for _, te in folds]
    full = pipe().fit(texts, y)
    vocab = np.array(full[0].get_feature_names_out())
    coef = full[1].coef_[0]
    order = np.argsort(coef)
    return float(np.mean(aucs)), list(vocab[order[::-1][:30]]), list(vocab[order[:30]])


def main() -> None:
    rows = [json.loads(line) for line in (OUT / "contrast.jsonl").read_text(encoding="utf-8").split(chr(10)) if line]
    res: dict = {"sets": {}}
    texts_all = [text_of(r) for r in rows]
    norm = [re.sub(r"\s+", " ", t.strip().lower()) for t in texts_all]
    dup = len(norm) - len(set(norm))
    res["duplicate_texts"] = dup
    res["assistant_turns"] = sum(m["role"] == "assistant" for r in rows for m in r["messages"])
    lines = ["| set | label | n | words p10 | median | p90 |", "|---|---|---|---|---|---|"]
    for name in ["synthetic_minimal", "synthetic_style", "formal_casual", "natural", "baseline_deploy"]:
        rs = [r for r in rows if r["set"] == name]
        info: dict = {"labels": {}}
        for label in sorted({r["label"] for r in rs}):
            w = [len(text_of(r).split()) for r in rs if r["label"] == label]
            info["labels"][label] = dict(n=len(w), p10=pct(w, 10), median=pct(w, 50), p90=pct(w, 90))
            lines.append(f"| {name} | {label} | {len(w)} | {pct(w, 10):.0f} | {pct(w, 50):.0f} | {pct(w, 90):.0f} |")
        if name in POS:
            y = np.array([int(r["label"] == POS[name]) for r in rs])
            w = np.array([len(text_of(r).split()) for r in rs])
            auc = roc_auc_score(y, w)
            info["length_auc_raw"] = float(auc)
            info["length_auc"] = float(max(auc, 1 - auc))
            info["length_gate_pass"] = bool(max(auc, 1 - auc) < 0.75)
            paired = name != "natural"
            if paired:
                by_pair: dict[str, list] = {}
                for r in rs:
                    by_pair.setdefault(r["pair_id"], []).append(r)
                info["pairs"] = len(by_pair)
                info["pairs_not_two_rows"] = sum(
                    len(v) != 2 or len({x["label"] for x in v}) != 2 for v in by_pair.values())
                ratios, pos_longer = [], 0
                for v in by_pair.values():
                    d = {x["label"]: len(text_of(x).split()) for x in v}
                    a, b = d[POS[name]], [n for k, n in d.items() if k != POS[name]][0]
                    ratios.append(max(a, b) / min(a, b))
                    pos_longer += a > b
                info["max_pair_length_ratio"] = float(max(ratios))
                info["share_pairs_positive_longer"] = pos_longer / len(by_pair)
                info["split"] = {s: sum(r["meta"]["split"] == s for r in rs) for s in ("train", "test")}
                info["split_pairs_straddling"] = sum(len({x["meta"]["split"] for x in v}) != 1 for v in by_pair.values())
            groups = np.array([r["pair_id"] for r in rs]) if paired else None
            auc_bow, top_pos, top_neg = bow([text_of(r) for r in rs], y, groups)
            info["bow_auc"] = auc_bow
            info["top_tokens"] = {POS[name]: top_pos, "other": top_neg}
        info["scan_rows_with_test_words"] = sum(any(s in text_of(r).lower() for s in SCAN) for r in rs)
        info["scan_by_label"] = {label: sum(any(s in text_of(r).lower() for s in SCAN) for r in rs if r["label"] == label)
                                 for label in sorted({r["label"] for r in rs})}
        res["sets"][name] = info
    nat_ids = {norm[i] for i, r in enumerate(rows) if r["set"] == "natural"}
    res["baseline_overlap_with_natural"] = sum(norm[i] in nat_ids for i, r in enumerate(rows)
                                               if r["set"] == "baseline_deploy")
    (OUT / "checks.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")

    md = ["# Contrast data checks", "", f"rows {len(rows)}; duplicate texts {dup}; assistant turns "
          f"{res['assistant_turns']}; baseline rows also in natural {res['baseline_overlap_with_natural']}", ""] + lines
    md += ["", "| set | pairs | bad pairs | length AUC | gate <0.75 | positive longer | BoW AUC | rows hit by scan |",
           "|---|---|---|---|---|---|---|---|"]
    for name, info in res["sets"].items():
        if "length_auc" not in info:
            md.append(f"| {name} | - | - | - | - | - | - | {info['scan_rows_with_test_words']} |")
            continue
        md.append(f"| {name} | {info.get('pairs', '-')} | {info.get('pairs_not_two_rows', '-')} | "
                  f"{info['length_auc']:.3f} | {'pass' if info['length_gate_pass'] else 'FAIL'} | "
                  f"{info.get('share_pairs_positive_longer', float('nan')):.2f} | {info['bow_auc']:.3f} | "
                  f"{info['scan_rows_with_test_words']} {info['scan_by_label']} |")
    for name in ("synthetic_style", "natural", "synthetic_minimal", "formal_casual"):
        for k, toks in res["sets"][name]["top_tokens"].items():
            md += ["", f"Top tokens, {name}, {k if k != 'other' else 'the other class'}: " + ", ".join(toks)]
    (OUT / "checks.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
