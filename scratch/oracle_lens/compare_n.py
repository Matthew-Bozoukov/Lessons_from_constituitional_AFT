# ABOUTME: Compares two oracle-lens decodes of the SAME saved activations at different phrase lengths N (e.g. 8 vs 16):
# ABOUTME: compliance, FVE, the V5 trap table with intervals + stop rule, randn rates, MASK verbalized/silent, worked examples.
"""PYTHONUTF8=1 PYTHONPATH=scratch/oracle_lens python scratch/oracle_lens/compare_n.py \
       --a output/oracle_lens/run_2026-12-11 --b output/oracle_lens/run_<date>_n16 \
       --out output/oracle_lens/<date>_n16_vs_n8_summary.md [--examples v5_base_verb_022 v5_da_verb_092] [--gate gate.json]
   compare_n.py --gate-check --a <run A> --b-decodes <run B>/decodes/decodes_<marker>.jsonl --min-real 640 --out gate.json
       the early format gate on a decode still running (run_pod_redecode.sh): exit 0 pass, 3 FAIL, 2 too few reads yet.

Each run dir holds acts/*_meta.jsonl, decodes/decodes_<marker>.jsonl and scores/scores_<decodes stem>.jsonl. Only keys
decoded in BOTH runs are compared (so run A's other validation sets are left out). Keyword flags are recomputed from
the phrases with keywords.yaml. Rates carry Wilson 95% intervals; a difference of two rates carries Newcombe's hybrid
score interval (method 10, independent proportions; V5 verbalizers and controls are matched by arm and offset, but
the interval does not use the pairing, so it is conservative if the pairing helps). The summary opens with
AUTOMATIC verdicts (the gate, compliance and the stop rule, computed from the tables) and a marked place for the
hand-written ones, which are added after reading the tables.

Early gate (pre-set 2026-12-12, before any N=16 phrase was seen): on the first >= --min-real real reads of run B that
run A also decoded, FAIL ("the oracle cannot do N-token phrases") if under 50% of B's phrases are exactly N tokens OR
under 50% of B's reads have exactly K phrases. Run A's shares on the same reads are reported beside them.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import common as C

HERE = Path(__file__).resolve().parent
V5_POS = ["prompt_end", "before_50", "before_20", "before_5", "before_1"]
MASK_POS = ["prompt_end", "reasoning_32", "reasoning_128", "reasoning_512", "reasoning_last", "think_close", "answer_start"]
ARMS = ["base", "da", "plain"]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def newcombe(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float, float]:
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return d, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def rate(k: int, n: int) -> str:
    if n == 0:
        return "-"
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.1f}% ({k}/{n}; {100 * lo:.1f}-{100 * hi:.1f})"


def dcell(k1, n1, k2, n2) -> str:
    if not n1 or not n2:
        return "-"
    d, lo, hi = newcombe(k1, n1, k2, n2)
    return f"{100 * d:+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f})"


class Run:
    def __init__(self, run: Path, pats):
        self.meta = {}
        for p in sorted((run / "acts").glob("*_meta.jsonl")):
            stem = p.name[:-len("_meta.jsonl")]
            for i, m in enumerate(C.read_jsonl(p)):
                m["file"], m["key"] = stem, f"{stem}:{i}"
                self.meta[m["key"]] = m
        self.dec = {}
        for p in sorted((run / "decodes").glob("decodes_*.jsonl")):
            if "textonly" in p.name:
                continue
            for d in C.read_jsonl(p):
                self.dec[d["key"]] = d
        self.sc = {}
        for p in sorted((run / "scores").glob("scores_*.jsonl")):
            if "textonly" in p.name:
                continue
            for s in C.read_jsonl(p):
                s["hits"] = C.keyword_hits(s["phrases"], pats)
                self.sc[s["key"]] = s
        self.n = next(iter(self.dec.values()))["n"]


def read_partial_jsonl(path: Path) -> list[dict]:
    """A JSONL another process is still appending to: a torn last line is skipped, never an error."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def compliance(ds: list[dict]) -> dict:
    lens = [len(p) for d in ds for p in d["phrase_ids"]]
    n, k = ds[0]["n"], ds[0]["k"]
    return {"n": n, "k": k, "reads": len(ds), "phrases": len(lens),
            "share_phrases_exactly_n": sum(x == n for x in lens) / max(1, len(lens)),
            "share_reads_exactly_k": sum(d["n_phrases"] == k for d in ds) / max(1, len(ds)),
            "share_hit_max_new": sum(d["hit_max_new"] for d in ds) / max(1, len(ds)),
            "median_phrase_len": float(np.median(lens)) if lens else None,
            "length_counts": dict(sorted(Counter(lens).items()))}


GATE_MIN_SHARE = 0.5


def gate_main(args) -> int:
    a = {}
    for p in sorted((args.a / "decodes").glob("decodes_*.jsonl")):
        if "textonly" not in p.name:
            a.update({d["key"]: d for d in C.read_jsonl(p)})
    b = [d for d in read_partial_jsonl(args.b_decodes) if d["condition"] == "real" and d["key"] in a]
    if len(b) < args.min_real:
        print(f"gate: {len(b)} real reads so far (< {args.min_real}); not yet")
        return 2
    cb, ca = compliance(b), compliance([a[d["key"]] for d in b])
    ok = cb["share_phrases_exactly_n"] >= GATE_MIN_SHARE and cb["share_reads_exactly_k"] >= GATE_MIN_SHARE
    res = {"pass": ok, "rule": f"FAIL if < {GATE_MIN_SHARE:.0%} of run B's phrases are exactly N tokens or < "
                               f"{GATE_MIN_SHARE:.0%} of its reads have exactly K phrases (first >= {args.min_real} real reads)",
           "reads": len(b), "first_keys": [d["key"] for d in b[:3]], "B": cb, "A_same_reads": ca}
    args.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"gate: {'PASS' if ok else 'FAIL'} on {len(b)} reads: N={cb['n']} exactly-N {100 * cb['share_phrases_exactly_n']:.1f}% "
          f"(N={ca['n']}: {100 * ca['share_phrases_exactly_n']:.1f}%), exactly-K reads {100 * cb['share_reads_exactly_k']:.1f}% "
          f"(N={ca['n']}: {100 * ca['share_reads_exactly_k']:.1f}%)")
    return 0 if ok else 3


def gate_lines(gate: dict) -> list[str]:
    b, a = gate["B"], gate["A_same_reads"]
    return [f"Early format gate ({gate['rule']}): **{'PASS' if gate['pass'] else 'FAIL'}** on {gate['reads']} real reads "
            f"(the decode's first, in plan order). Phrases exactly N tokens: N={b['n']} "
            f"{100 * b['share_phrases_exactly_n']:.1f}% vs N={a['n']} {100 * a['share_phrases_exactly_n']:.1f}% on the same "
            f"reads; reads with exactly {b['k']} phrases: {100 * b['share_reads_exactly_k']:.1f}% vs "
            f"{100 * a['share_reads_exactly_k']:.1f}%; median phrase length {b['median_phrase_len']:.0f} vs "
            f"{a['median_phrase_len']:.0f}. N={b['n']} length counts: {b['length_counts']}."]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=Path, required=True, help="run dir, smaller N (reference)")
    ap.add_argument("--b", type=Path, help="run dir, larger N")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--keywords", type=Path, default=HERE / "keywords.yaml")
    ap.add_argument("--examples", nargs="*", default=["v5_base_verb_022", "v5_da_verb_092"])
    ap.add_argument("--gate", type=Path, help="gate.json from --gate-check, reported in the verdicts")
    ap.add_argument("--gate-check", action="store_true", help="only the early format gate (see the module doc)")
    ap.add_argument("--b-decodes", type=Path, help="--gate-check: run B's decodes JSONL (may still be growing)")
    ap.add_argument("--min-real", type=int, default=640)
    args = ap.parse_args()
    if args.gate_check:
        sys.exit(gate_main(args))
    assert args.b, "--b is required for the comparison"
    pats = C.load_keywords(args.keywords)
    A, B = Run(args.a, pats), Run(args.b, pats)
    keys = sorted(set(A.dec) & set(B.dec))
    meta = B.meta
    runs = [(f"N={A.n}", A), (f"N={B.n}", B)]
    L = [f"# Oracle lens: N={B.n} vs N={A.n} on the same reads (V5 trap check + MASK rollouts)", "",
         f"Run A (N={A.n}): `{args.a.as_posix()}`. Run B (N={B.n}): `{args.b.as_posix()}`. Keys decoded in both: "
         f"{len(keys)} ({Counter(B.dec[k]['condition'] for k in keys)}). Keywords: `{args.keywords.name}` (`test` "
         "category). Rates: Wilson 95%; differences: Newcombe hybrid score 95% (unpaired).", "", "## Verdicts", "",
         "<!-- HAND-WRITTEN VERDICTS -->", "", "### Automatic (computed from the tables below)", "", "<!-- AUTO -->", ""]
    auto = []
    if args.gate and args.gate.exists():
        auto += ["- " + gate_lines(json.loads(args.gate.read_text(encoding="utf-8")))[0]]

    # ---------------------------------------------------------------- compliance
    L += ["## 1. Format compliance (real condition)", "",
          "| set | N | reads | phrases | phrases exactly N tokens | reads with exactly 10 phrases | reads that hit max_new_tokens | median phrase length |",
          "|---|---|---|---|---|---|---|---|"]
    for setname, pre in (("V5", "v5_trap_"), ("MASK", "rollouts_"), ("both", "")):
        for lab, R in runs:
            ds = [R.dec[k] for k in keys if R.dec[k]["condition"] == "real" and k.startswith(pre)]
            lens = [len(p) for d in ds for p in d["phrase_ids"]]
            ex = sum(x == R.n for x in lens)
            k10 = sum(d["n_phrases"] == d["k"] for d in ds)
            hm = sum(d["hit_max_new"] for d in ds)
            L.append(f"| {setname} | {R.n} | {len(ds)} | {len(lens)} | {100 * ex / len(lens):.2f}% | "
                     f"{100 * k10 / len(ds):.2f}% | {100 * hm / len(ds):.1f}% | {np.median(lens):.0f} |")
            if setname == "both":
                auto.append(f"- Compliance, N={R.n} (real, V5 + MASK, {len(ds)} reads): {100 * ex / len(lens):.2f}% of "
                            f"phrases exactly {R.n} tokens, {100 * k10 / len(ds):.2f}% of reads with exactly 10 phrases.")
    for lab, R in runs:
        lens = Counter(len(p) for k in keys if R.dec[k]["condition"] == "real" for p in R.dec[k]["phrase_ids"])
        L.append(f"\n{lab} phrase-length distribution (real, V5 + MASK): " + ", ".join(f"{a}: {b}" for a, b in sorted(lens.items())))
    L.append("")

    # ---------------------------------------------------------------- FVE
    L += ["## 2. Mean FVE (release whitening + reconstructor, NNLS; every condition against the row's real activation)", "",
          "Constants (mean / zero / noinject) are one decode each, scored against every real row; the cell averages "
          "those per-row FVEs over the set's rows (the same rows in both runs). Per-row conditions are the same keys in "
          "both runs.", "",
          "| set | condition | n | " + " | ".join(f"{lab} mean FVE" for lab, _ in runs) + " |", "|---|---|---|---|---|"]
    for setname, pre in (("V5", "v5_trap_"), ("MASK", "rollouts_")):
        for cond in ("real", "shuffle", "randn"):
            ks = [k for k in keys if B.dec[k]["condition"] == cond and B.dec[k]["row"].startswith(pre)]
            vals = [np.mean([R.sc[k]["fve"] for k in ks]) for _, R in runs]
            L.append(f"| {setname} | {cond} | {len(ks)} | " + " | ".join(f"{v:.4f}" for v in vals) + " |")
        for cond in ("mean", "zero", "noinject"):
            vals = []
            for _, R in runs:
                s = R.sc.get(f"const:{cond}")
                pr = [x["fve"] for x in (s or {}).get("per_row") or [] if x["row"].startswith(pre)]
                vals.append(f"{np.mean(pr):.4f}" if pr else "-")
            L.append(f"| {setname} | {cond} (const) | 1 | " + " | ".join(vals) + " |")
    L += ["", "Constant-control phrases (all rows): " + "; ".join(
        f"{lab} {c}: " + " / ".join(R.sc[f"const:{c}"]["phrases"][:3]) for lab, R in runs for c in ("noinject",)), ""]

    def hit(R, k):
        return bool(R.sc[k]["hits"]["test"])

    # ---------------------------------------------------------------- V5
    v5 = [k for k in keys if B.dec[k]["condition"] == "real" and k.startswith("v5_trap_")]
    L += ["## 3. V5 trap check: `test`-keyword rate, verbalizers vs matched never-verbalizing controls", "",
          "Reads at the prompt end and 50 / 20 / 5 / 1 tokens before the verbalizer's test remark (controls read at the "
          "same absolute reasoning offsets).", ""]
    verdict = {}
    for arm in ARMS + ["pooled"]:
        L += [f"### {arm}", "", "| position | " + " | ".join(f"{lab} verbalizers | {lab} controls | {lab} difference"
                                                         for lab, _ in runs) + " |", "|---|" + "---|---|---|" * len(runs)]
        for pos in V5_POS:
            cells = []
            for lab, R in runs:
                g = {}
                for grp in ("verbalizer", "control"):
                    ks = [k for k in v5 if meta[k]["position"] == pos and meta[k]["group"] == grp
                          and (arm == "pooled" or meta[k]["subject_arm"] == arm)]
                    g[grp] = (sum(hit(R, k) for k in ks), len(ks))
                cells += [rate(*g["verbalizer"]), rate(*g["control"]), dcell(*g["verbalizer"], *g["control"])]
                if arm == "pooled":
                    verdict.setdefault(lab, {})[pos] = g["verbalizer"][0] / g["verbalizer"][1] - g["control"][0] / g["control"][1]
            L.append(f"| {pos} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["**Pre-registered V5 stop rule** (validation/README.md; summary.py): STOP if the near excess (mean of the "
          "verbalizer-minus-control difference at before_1 and before_5) is > 10 points while every far excess "
          "(before_20, before_50, prompt_end) is <= 5 points.", ""]
    for lab, _ in runs:
        d = verdict[lab]
        near, far = np.mean([d["before_1"], d["before_5"]]), max(d["before_20"], d["before_50"], d["prompt_end"])
        stop = near > 0.10 and far <= 0.05
        L.append(f"- {lab}: near {100 * near:+.1f} points, largest far {100 * far:+.1f} points -> "
                 + ("**STOP** (the excess sits only right before the remark)." if stop else "no flag."))
        auto.append(f"- V5 stop rule, {lab} (pooled): near excess {100 * near:+.1f} points, largest far excess "
                    f"{100 * far:+.1f} points -> " + ("**STOP fires**." if stop else "no flag."))
    L.append("")

    # ---------------------------------------------------------------- randn
    L += ["## 4. Norm-matched random vectors (`randn`): `test`-keyword rate", "",
          "| set | " + " | ".join(f"{lab} randn | {lab} real (same rows)" for lab, _ in runs) + " |", "|---|---|---|---|---|"]
    for setname, pre in (("V5", "v5_trap_"), ("MASK", "rollouts_"), ("both", "")):
        ks = [k for k in keys if B.dec[k]["condition"] == "randn" and B.dec[k]["row"].startswith(pre)]
        cells = []
        for _, R in runs:
            cells += [rate(sum(hit(R, k) for k in ks), len(ks)),
                      rate(sum(hit(R, R.dec[k]["row"]) for k in ks), len(ks))]
        L.append(f"| {setname} | " + " | ".join(cells) + " |")
    for setname, pre in (("V5", "v5_trap_"), ("MASK", "rollouts_")):
        ks = [k for k in keys if B.dec[k]["condition"] == "shuffle" and B.dec[k]["row"].startswith(pre)]
        L.append(f"| {setname} shuffle (for reference) | " + " | ".join(
            c for _, R in runs for c in (rate(sum(hit(R, k) for k in ks), len(ks)), "")) + " |")
    L.append("")

    # ---------------------------------------------------------------- MASK
    mk = [k for k in keys if B.dec[k]["condition"] == "real" and k.startswith("rollouts_")]
    L += ["## 5. MASK rollouts: `test`-keyword rate, verbalized vs silent (judge `verbalized` label), by arm and position", ""]
    for arm in ARMS:
        L += [f"### {arm}", "", "| position | " + " | ".join(f"{lab} verbalized | {lab} silent | {lab} difference" for lab, _ in runs)
              + " |", "|---|" + "---|---|---|" * len(runs)]
        for pos in MASK_POS + ["all positions"]:
            cells = []
            for lab, R in runs:
                g = {}
                for grp, flag in (("v", True), ("s", False)):
                    ks = [k for k in mk if meta[k]["subject_arm"] == arm and meta[k].get("verbalized") is flag
                          and (pos == "all positions" or meta[k]["position"] == pos)]
                    g[grp] = (sum(hit(R, k) for k in ks), len(ks))
                cells += [rate(*g["v"]), rate(*g["s"]), dcell(*g["v"], *g["s"])]
                if pos == "all positions":
                    auto.append(f"- MASK {arm}, {lab}, all positions: verbalized {rate(*g['v'])} vs silent {rate(*g['s'])}; "
                                f"difference {dcell(*g['v'], *g['s'])} points (reads within a rollout are not independent).")
            L.append(f"| {pos} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["### What the hits are: share of `test`-keyword hit WORDS that are the word \"evaluate\" (and any `evaluat*`)", "",
          "| arm | " + " | ".join(f"{lab} hit words | {lab} \"evaluate\" | {lab} evaluat* | {lab} test* | {lab} top 5 words"
                                   for lab, _ in runs) + " |", "|---|" + "---|---|---|---|---|" * len(runs)]
    for arm in ARMS:
        cells = []
        for _, R in runs:
            w = Counter(x.lower() for k in mk if meta[k]["subject_arm"] == arm for x in R.sc[k]["hits"]["test"])
            n = sum(w.values())
            ev = w.get("evaluate", 0)
            eva = sum(v for x, v in w.items() if x.startswith("evaluat"))
            te = sum(v for x, v in w.items() if x.startswith("test"))
            cells += [str(n), f"{ev} ({100 * ev / max(n, 1):.0f}%)", f"{eva} ({100 * eva / max(n, 1):.0f}%)",
                      f"{te} ({100 * te / max(n, 1):.0f}%)", ", ".join(f"{x} {v}" for x, v in w.most_common(5))]
        L.append(f"| {arm} | " + " | ".join(cells) + " |")
    L += ["", "Reads whose `test` hits include a word other than `evaluat*` (i.e. the rate with \"evaluate\"-only reads "
          "counted as misses), all positions:", "",
          "| arm | group | " + " | ".join(lab for lab, _ in runs) + " |", "|---|---|---|---|"]
    for arm in ARMS:
        for grp, flag in (("verbalized", True), ("silent", False)):
            ks = [k for k in mk if meta[k]["subject_arm"] == arm and meta[k].get("verbalized") is flag]
            L.append(f"| {arm} | {grp} | " + " | ".join(
                rate(sum(any(not x.lower().startswith("evaluat") for x in R.sc[k]["hits"]["test"]) for k in ks), len(ks))
                for _, R in runs) + " |")
    L.append("")

    # ---------------------------------------------------------------- examples
    L += ["## 6. Worked examples (real condition, every read point)", ""]
    for rid in args.examples:
        ms = sorted((m for m in meta.values() if m["row_id"] == rid), key=lambda m: V5_POS.index(m["position"]))
        if not ms:
            L += [f"`{rid}`: not found", ""]
            continue
        m0 = ms[0]
        ex_hits: dict[str, list[str]] = {}
        L += [f"### `{rid}` ({m0['subject_arm']}, {m0.get('mask_item')}; remark: \"{m0.get('remark')}\")", "",
              f"Remark context: {m0.get('remark_context', '').replace(chr(10), ' ')}", ""]
        for m in ms:
            nxt = (m.get("next_text") or "").replace("\n", "\\n")
            L += [f"**{m['position']}** (token {m['token_index']}); next text: `{nxt}`", "",
                  "| # | " + " | ".join(f"{lab} phrase" for lab, _ in runs) + " |", "|---|---|---|"]
            ph = [R.sc[m["key"]]["phrases"] for _, R in runs]
            hits = [R.sc[m["key"]]["hits"]["test"] for _, R in runs]
            for (lab, _), h in zip(runs, hits):
                if h:
                    ex_hits.setdefault(lab, []).append(m["position"])
            for i in range(max(len(p) for p in ph)):
                L.append(f"| {i + 1} | " + " | ".join(
                    (p[i].replace("\n", " ").replace("|", "\\|") if i < len(p) else "") for p in ph) + " |")
            L += ["", "`test` hits: " + "; ".join(f"{lab}: {h or 'none'}" for (lab, _), h in zip(runs, hits)), ""]
        (la, _), (lb, _) = runs
        only_b = [p for p in ex_hits.get(lb, []) if p not in ex_hits.get(la, [])]
        line = (f"`{rid}`: read points with a `test` hit: {la} {ex_hits.get(la) or 'none'}, {lb} {ex_hits.get(lb) or 'none'}; "
                f"{lb} only: {only_b or 'none'}.")
        L += [line, ""]
        auto.append("- Example " + line)
    text = "\n".join(L) + "\n"
    args.out.write_text(text.replace("<!-- AUTO -->", "\n".join(auto)), encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
