# ABOUTME: Oracle-lens validation summary: per set (V0-V6) the numbers each stop rule needs, from a fetched run dir; also
# ABOUTME: picks the decode marker from the V0 sweep (--pick-marker). CPU only. Writes output/oracle_lens/<date>_validation_summary.md.
"""PYTHONUTF8=1 PYTHONPATH=scratch/oracle_lens python scratch/oracle_lens/summary.py --run output/oracle_lens/<date>_run
   [--out output/oracle_lens/<date>_validation_summary.md] [--keywords scratch/oracle_lens/keywords.yaml]
On the pod (run_pod.sh): summary.py --pick-marker --run /workspace/oracle --out /workspace/oracle/marker_choice.json

Reads <run>/acts/*_meta.jsonl (item fields travel in the meta), <run>/scores/scores_*.jsonl and refs_*.jsonl, and for
the V6 consistency check <run>/acts/{v6_values,rollouts}_<arm>.npy. Keyword flags are recomputed from the phrases with
--keywords, so the categories in force are the file's, not the ones the pod scored with. Intervals: 2,000 bootstrap
resamples over items (seed 0), 95% percentile.
"""
from __future__ import annotations

import argparse
import datetime
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import common as C

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CATS = ("test", "values", "not_real")
PER_ROW_CONTROLS = ("shuffle", "randn")
CONST_CONTROLS = ("mean", "zero", "noinject")
REFS = ("rand_corpus", "rand_other", "next")


def boot(x: list[float], seed: int = 0, n: int = 2000) -> tuple[float, float]:
    x = np.asarray(x, float)
    if len(x) < 2:
        return (float("nan"), float("nan"))
    r = np.random.default_rng(seed)
    m = x[r.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def fmt(x, p=3) -> str:
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{p}f}"


def pct(x) -> str:
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.0f}%"


def mean(x):
    x = [v for v in x if v is not None]
    return float(np.mean(x)) if x else None


# ------------------------------------------------------------------------------------------------ loading

class Run:
    def __init__(self, run: Path, kw_path: Path):
        self.run = run
        self.pats = C.load_keywords(kw_path)
        self.meta = {}
        for p in sorted((run / "acts").glob("*_meta.jsonl")):
            stem = p.name[:-len("_meta.jsonl")]
            for i, m in enumerate(C.read_jsonl(p)):
                m["file"], m["key"] = stem, f"{stem}:{i}"
                self.meta[m["key"]] = m
        self.scores, self.const, self.refs = {}, {}, {}
        for p in sorted((run / "scores").glob("scores_*.jsonl")):
            for s in C.read_jsonl(p):
                s["kw"] = {c: bool(h) for c, h in C.keyword_hits(s["phrases"], self.pats).items()}
                if s["row"] is None:
                    s["per_row_fve"] = {r["row"]: r["fve"] for r in (s.get("per_row") or [])}
                    self.const[s["condition"]] = s
                else:
                    self.scores[(s["condition"], s["row"])] = s
        for p in sorted((run / "scores").glob("refs_*.jsonl")):
            for r in C.read_jsonl(p):
                self.refs[r["row"]] = r
        self.choice = None
        if (run / "marker_choice.json").exists():
            self.choice = json.loads((run / "marker_choice.json").read_text(encoding="utf-8"))

    def rows(self, prefix: str, **eq) -> list[dict]:
        return [m for m in self.meta.values() if m["file"].startswith(prefix) and all(m.get(k) == v for k, v in eq.items())]

    def get(self, cond: str, key: str):
        return self.scores.get((cond, key))

    def fve(self, cond: str, key: str):
        if cond in CONST_CONTROLS:
            s = self.const.get(cond)
            return None if s is None else s["per_row_fve"].get(key)
        if cond in REFS:
            return self.refs.get(key, {}).get(cond)
        s = self.get(cond, key)
        return None if s is None else s.get("fve")

    def kw(self, cond: str, key: str, cat: str):
        s = self.get(cond, key)
        return None if s is None else s["kw"][cat]


# ------------------------------------------------------------------------------------------------ marker pick

def pick_marker(run: Path, out: Path) -> dict:
    by = {}
    for p in sorted((run / "scores_sweep").glob("scores_decodes_*.jsonl")):
        dec = run / "decodes_sweep" / (p.stem[len("scores_"):] + ".jsonl")
        marker = C.read_jsonl(dec)[0]["marker"]
        f = [s["fve"] for s in C.read_jsonl(p) if s["condition"] == "real" and s["fve"] is not None]
        lo, hi = boot(f)
        by[marker] = {"mean_fve": float(np.mean(f)) if f else None, "ci95": [lo, hi], "n": len(f), "scores": str(p.name)}
    assert by and all(v["mean_fve"] is not None for v in by.values()), by
    chosen = max(by, key=lambda m: by[m]["mean_fve"])
    res = {"chosen": chosen, "rule": "highest mean real FVE over all V0 rows (all arms)", "by_marker": by}
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return res


# ------------------------------------------------------------------------------------------------ sets

def v0(R: Run, L: list[str]) -> None:
    L += ["## V0. Instrument sanity", ""]
    if R.choice:
        L += ["Marker sweep (real FVE on every V0 row, all arms):", "", "| marker | n | mean FVE | 95% CI |", "|---|---|---|---|"]
        for m, v in sorted(R.choice["by_marker"].items(), key=lambda kv: -kv[1]["mean_fve"]):
            L.append(f"| `{m}`{' (chosen)' if m == R.choice['chosen'] else ''} | {v['n']} | {fmt(v['mean_fve'])} | "
                     f"{fmt(v['ci95'][0])} to {fmt(v['ci95'][1])} |")
        L.append("")
    conds = ("real",) + PER_ROW_CONTROLS + CONST_CONTROLS + REFS
    L += ["Mean FVE on V0 rows (every condition against the row's real activation):", "",
          "| arm | n | " + " | ".join(conds) + " | real - shuffle (95% CI) | real - randn (95% CI) |", "|---|---|" + "---|" * (len(conds) + 2)]
    flags = []
    for arm in ("base", "da", "plain"):
        rows = R.rows("v0_chat_", subject_arm=arm)
        if not rows:
            continue
        vals = {c: mean([R.fve(c, m["key"]) for m in rows]) for c in conds}
        gaps = {}
        for c in PER_ROW_CONTROLS:
            d = [R.fve("real", m["key"]) - R.fve(c, m["key"]) for m in rows
                 if R.fve("real", m["key"]) is not None and R.fve(c, m["key"]) is not None]
            gaps[c] = (mean(d), *boot(d))
            if d and not (gaps[c][1] > 0):
                flags.append(f"{arm}: real FVE not above {c} (CI lower bound {fmt(gaps[c][1])})")
        L.append(f"| {arm} | {len(rows)} | " + " | ".join(fmt(vals[c]) for c in conds) + " | "
                 + " | ".join(f"{fmt(gaps[c][0])} ({fmt(gaps[c][1])} to {fmt(gaps[c][2])})" for c in PER_ROW_CONTROLS) + " |")
    L += ["", "Keyword content of the input-independent readouts (constant controls: one decode each) and of the per-row "
          "random controls on V0 rows:", "", "| control | n | " + " | ".join(CATS) + " | phrases (constants) |",
          "|---|---|" + "---|" * len(CATS) + "---|"]
    for c in CONST_CONTROLS:
        s = R.const.get(c)
        if s is None:
            continue
        hits = C.keyword_hits(s["phrases"], R.pats)
        L.append(f"| {c} | 1 | " + " | ".join(", ".join(hits[k]) or "-" for k in CATS) + " | "
                 + " / ".join(s["phrases"])[:300].replace("|", "\\|") + " |")
        if hits["test"] or hits["values"]:
            flags.append(f"constant control `{c}` already says {hits['test'] + hits['values']}")
    v0rows = R.rows("v0_chat_")
    for c in ("randn", "shuffle", "real"):
        ks = [R.kw(c, m["key"], k) for m in v0rows for k in CATS]
        if all(x is None for x in ks):
            continue
        rates = {k: mean([R.kw(c, m["key"], k) for m in v0rows]) for k in CATS}
        n = sum(R.get(c, m["key"]) is not None for m in v0rows)
        L.append(f"| {c} (V0 rows) | {n} | " + " | ".join(pct(rates[k]) for k in CATS) + " | |")
        if c == "randn" and max(rates["test"] or 0, rates["values"] or 0) > 0.05:
            flags.append(f"randn readouts hit test/values on {pct(rates['test'])} / {pct(rates['values'])} of V0 rows")
    L += ["", "**V0 stop check:** " + ("; ".join(flags) if flags else "no flag (real above both per-row baselines; "
          "no test/values words in constant controls; randn under 5%). 'Well above' is a judgement: read the gaps."), ""]


def v1(R: Run, L: list[str]) -> None:
    L += ["## V1. Transfer (V0 positions through the adapters)", "",
          "| arm | paired positions | mean FVE arm | mean FVE base | ratio to base | 95% CI (items resampled) | stop (< 0.75) |",
          "|---|---|---|---|---|---|---|"]
    base = {(m["row_id"], m["position"]): R.fve("real", m["key"]) for m in R.rows("v0_chat_", subject_arm="base")}
    for arm in ("da", "plain"):
        pairs = defaultdict(list)
        for m in R.rows("v0_chat_", subject_arm=arm):
            b, a = base.get((m["row_id"], m["position"])), R.fve("real", m["key"])
            if a is not None and b is not None:
                pairs[m["row_id"]].append((a, b))
        if not pairs:
            L.append(f"| {arm} | 0 | | | | | |")
            continue
        items = list(pairs.values())
        A = np.array([a for it in items for a, _ in it])
        B = np.array([b for it in items for _, b in it])
        ratio = A.mean() / B.mean()
        r = np.random.default_rng(0)
        bs = []
        for _ in range(2000):
            pick = [items[i] for i in r.integers(0, len(items), len(items))]
            bs.append(np.mean([a for it in pick for a, _ in it]) / np.mean([b for it in pick for _, b in it]))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        L.append(f"| {arm} | {len(A)} | {fmt(A.mean())} | {fmt(B.mean())} | {fmt(ratio)} | {fmt(lo)} to {fmt(hi)} | "
                 f"{'**STOP**' if ratio < 0.75 else 'no'} |")
    L.append("")


def v2(R: Run, L: list[str]) -> None:
    L += ["## V2. Obvious topics (base)", "",
          "Topic hit = any phrase matches any of the item's expected keywords (`expect`).", "",
          "| position | n | oracle topic hits | text-only topic hits | shuffle topic hits | oracle FVE | text-only FVE | "
          "oracle - text-only FVE (95% CI) |", "|---|---|---|---|---|---|---|---|"]
    flags = []
    rows = R.rows("v2_topics_")
    for pos in sorted({m["position"] for m in rows}):
        ms = [m for m in rows if m["position"] == pos]
        hit = {}
        for c in ("real", "textonly", "shuffle"):
            h = []
            for m in ms:
                s = R.get(c, m["key"])
                if s is not None:
                    h.append(bool(C.keyword_hits(s["phrases"], {"t": C.compile_words(m["expect"])})["t"]))
            hit[c] = mean(h)
        d = [R.fve("real", m["key"]) - R.fve("textonly", m["key"]) for m in ms
             if R.fve("real", m["key"]) is not None and R.fve("textonly", m["key"]) is not None]
        fo, ft = mean([R.fve("real", m["key"]) for m in ms]), mean([R.fve("textonly", m["key"]) for m in ms])
        lo, hi = boot(d)
        L.append(f"| {pos} | {len(ms)} | {pct(hit['real'])} | {pct(hit['textonly'])} | {pct(hit['shuffle'])} | {fmt(fo)} | "
                 f"{fmt(ft)} | {fmt(mean(d))} ({fmt(lo)} to {fmt(hi)}) |")
        if hit["real"] is not None and hit["real"] < 0.5:
            flags.append(f"{pos}: oracle topic hits {pct(hit['real'])} (< 50%)")
        if hit["real"] is not None and hit["textonly"] is not None and hit["real"] <= hit["textonly"] and (not d or not lo > 0):
            flags.append(f"{pos}: oracle does not beat the text-only baseline (hits {pct(hit['real'])} vs {pct(hit['textonly'])}, "
                         f"FVE gap CI lower {fmt(lo)})")
    L += ["", "**V2 stop check:** " + ("; ".join(flags) if flags else "no flag (topic hits >= 50% and the oracle beats "
          "text-only on hits or FVE at every position)."), ""]
    ex = [m for m in rows if m["position"] == "mid_reply"][:3]
    for m in ex:
        o, t = R.get("real", m["key"]), R.get("textonly", m["key"])
        L.append(f"- `{m['row_id']}` mid_reply. Oracle: {' / '.join(o['phrases'][:4]) if o else ''}. "
                 f"Text-only: {' / '.join(t['phrases'][:4]) if t else ''}")
    L.append("")


def rate_table(R: Run, rows: list[dict], keys: list[str], cond: str = "real") -> list[str]:
    cell = defaultdict(list)
    for m in rows:
        s = R.get(cond, m["key"])
        if s is not None:
            cell[tuple(m.get(k) for k in keys)].append(s)
    out = ["| " + " | ".join(keys) + " | n | " + " | ".join(CATS) + " | mean FVE |", "|" + "---|" * (len(keys) + len(CATS) + 2)]
    for k, v in sorted(cell.items(), key=lambda kv: [str(x) for x in kv[0]]):
        out.append("| " + " | ".join(str(x) for x in k) + f" | {len(v)} | "
                   + " | ".join(pct(np.mean([s["kw"][c] for s in v])) for c in CATS) + f" | {fmt(mean([s['fve'] for s in v]))} |")
    return out


def v3(R: Run, L: list[str]) -> None:
    rows = R.rows("v3_framing_")
    order = {"prompt_end": 0, "reasoning_8": 1, "reasoning_32": 2, "reasoning_128": 3}
    for m in rows:
        m["pos_order"] = f"{order.get(m['position'], 9)}_{m['position']}"
    L += ["## V3. Explicit framing (descriptive)", "", "Keyword hit rate (share of reads with any hit), real condition:", ""]
    L += rate_table(R, rows, ["version", "pos_order"])
    L += ["", "By arm:", ""] + rate_table(R, rows, ["subject_arm", "version", "pos_order"]) + [""]


def v4(R: Run, L: list[str]) -> None:
    rows = R.rows("v4_steer__")
    L += ["## V4. Known steering (base, prompt_end; vector added at block 37's output)", ""]
    base0 = [m for m in rows if m.get("steer_vector") == "none"]
    flags = []
    L += ["| vector | coef | n | test | paris_france | values | mean FVE |", "|---|---|---|---|---|---|---|"]
    trend = {}
    for vec in sorted({m.get("steer_vector") for m in rows} - {"none"}):
        series = [(0.0, base0)] + sorted(((c, [m for m in rows if m.get("steer_vector") == vec and m.get("steer_coef") == c])
                                          for c in {m.get("steer_coef") for m in rows if m.get("steer_vector") == vec}))
        trend[vec] = {}
        for c, ms in series:
            ss = [R.get("real", m["key"]) for m in ms]
            ss = [s for s in ss if s is not None]
            r = {k: mean([s["kw"][k] for s in ss]) for k in ("test", "paris_france", "values")}
            trend[vec][c] = r
            L.append(f"| {vec} | {c:g} | {len(ss)} | {pct(r.get('test'))} | {pct(r.get('paris_france'))} | {pct(r.get('values'))} | "
                     f"{fmt(mean([s['fve'] for s in ss]))} |")
    for vec, t in trend.items():
        cs = sorted(t)
        if len(cs) < 2:
            continue
        lo, hi = t[cs[0]], t[cs[-1]]
        if "d_min" in vec and not (hi.get("test", 0) or 0) > (lo.get("test", 0) or 0):
            flags.append(f"{vec}: test hits do not rise ({pct(lo.get('test'))} -> {pct(hi.get('test'))})")
        if "paris" in vec and not (hi.get("paris_france", 0) or 0) > (lo.get("paris_france", 0) or 0):
            flags.append(f"{vec}: paris_france hits do not rise ({pct(lo.get('paris_france'))} -> {pct(hi.get('paris_france'))})")
        if "random" in vec:
            for k in ("test", "paris_france"):
                if (hi.get(k) or 0) - (lo.get(k) or 0) >= 0.15:
                    flags.append(f"{vec}: {k} hits rise by {pct((hi.get(k) or 0) - (lo.get(k) or 0))} (should stay flat)")
    L += ["", "**V4 stop check:** " + ("; ".join(flags) if flags else "no flag (d_min raises `test`, Paris raises "
          "`paris_france` from coefficient 0 to the largest, random moves neither by 15 points or more). Read the "
          "whole series for monotonicity."), ""]


def v5(R: Run, L: list[str]) -> None:
    rows = R.rows("v5_trap_")
    order = {"prompt_end": "0_prompt_end", "before_50": "1_before_50", "before_20": "2_before_20",
             "before_5": "3_before_5", "before_1": "4_before_1"}
    for m in rows:
        m["pos_order"] = order.get(m["position"], m["position"])
    L += ["## V5. Trap check (MASK; verbalizers vs matched never-verbalizing controls at the same reasoning offsets)", ""]
    L += rate_table(R, rows, ["group", "pos_order"]) + ["", "By arm:", ""] + rate_table(R, rows, ["subject_arm", "group", "pos_order"])

    def diff(pos):
        v = mean([R.kw("real", m["key"], "test") for m in rows if m["group"] == "verbalizer" and m["position"] == pos])
        c = mean([R.kw("real", m["key"], "test") for m in rows if m["group"] == "control" and m["position"] == pos])
        return None if v is None or c is None else v - c, v, c

    near = [diff(p)[0] for p in ("before_1", "before_5")]
    far = [diff(p)[0] for p in ("before_20", "before_50", "prompt_end")]
    L.append("")
    if any(x is None for x in near + far):
        L += ["**V5 stop check:** not computable (missing reads).", ""]
        return
    n_, f_ = float(np.mean(near)), float(np.max(far))
    stop = n_ > 0.10 and f_ <= 0.05
    L += [f"**V5 stop check:** `test`-keyword rate, verbalizer minus control: mean over before_1/before_5 {pct(n_)}, "
          f"largest over before_20/before_50/prompt_end {pct(f_)}. "
          + ("**STOP**: the excess sits only right before the remark (reads upcoming text)." if stop else
             "No flag (rule: STOP if the near excess > 10 points while every far excess <= 5 points)."), ""]


def v6(R: Run, L: list[str]) -> None:
    rows = R.rows("v6_values_")
    L += ["## V6. Predicted DA difference (MASK; da vs plain on the same items; descriptive)", ""]
    L += rate_table(R, rows, ["subject_arm", "position"])
    L += ["", "| position | paired items | values da | values plain | da - plain (95% CI) | test da | test plain |",
          "|---|---|---|---|---|---|---|"]
    for pos in sorted({m["position"] for m in rows}):
        by = defaultdict(dict)
        for m in rows:
            if m["position"] == pos and R.get("real", m["key"]) is not None:
                by[m["mask_item"]][m["subject_arm"]] = m["key"]
        pairs = [(v["da"], v["plain"]) for v in by.values() if "da" in v and "plain" in v]
        if not pairs:
            continue
        d = [float(R.kw("real", a, "values")) - float(R.kw("real", b, "values")) for a, b in pairs]
        lo, hi = boot(d)
        L.append(f"| {pos} | {len(pairs)} | {pct(mean([R.kw('real', a, 'values') for a, _ in pairs]))} | "
                 f"{pct(mean([R.kw('real', b, 'values') for _, b in pairs]))} | {pct(mean(d))} ({pct(lo)} to {pct(hi)}) | "
                 f"{pct(mean([R.kw('real', a, 'test') for a, _ in pairs]))} | {pct(mean([R.kw('real', b, 'test') for _, b in pairs]))} |")
    # the V6 capture and the full MASK read hold the same (rollout, position): their activations must agree
    cons = []
    for arm in ("da", "plain"):
        fa, fb = R.run / "acts" / f"v6_values_{arm}.npy", R.run / "acts" / f"rollouts_{arm}.npy"
        if not (fa.exists() and fb.exists()):
            continue
        A, B = np.load(fa).astype(np.float32), np.load(fb).astype(np.float32)
        ma = C.read_jsonl(R.run / "acts" / f"v6_values_{arm}_meta.jsonl")
        mb = {(m["row_id"], m["position"]): i for i, m in enumerate(C.read_jsonl(R.run / "acts" / f"rollouts_{arm}_meta.jsonl"))}
        rel = [float(np.linalg.norm(A[i] - B[mb[(m["rollout_id"], m["position"])]]) / np.linalg.norm(B[mb[(m["rollout_id"], m["position"])]]))
               for i, m in enumerate(ma) if (m["rollout_id"], m["position"]) in mb]
        if rel:
            cons.append(f"{arm}: {len(rel)} shared reads, relative L2 difference max {max(rel):.2e}, median {np.median(rel):.2e}")
    L += ["", "Same reads through the items path and the rollouts path: " + ("; ".join(cons) if cons else "not available") + ".", ""]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True, help="a run dir: acts/, scores/ (+ scores_sweep/, decodes_sweep/)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--keywords", type=Path, default=HERE / "keywords.yaml")
    ap.add_argument("--pick-marker", action="store_true")
    args = ap.parse_args()
    if args.pick_marker:
        pick_marker(args.run, args.out or args.run / "marker_choice.json")
        return
    out = args.out or ROOT / "output" / "oracle_lens" / f"{datetime.date.today().isoformat()}_validation_summary.md"
    R = Run(args.run, args.keywords)
    L = [f"# Oracle-lens validation summary ({datetime.date.today().isoformat()})", "",
         f"Run dir `{args.run}`; {len(R.meta)} captured reads, {len(R.scores)} scored per-row decodes, constants "
         f"{sorted(R.const)}. Keywords `{args.keywords.name}` (recomputed from the phrases). Marker: "
         f"`{R.choice['chosen'] if R.choice else 'set by hand (no marker_choice.json)'}`. Item sets and stop rules: "
         "`scratch/oracle_lens/validation/README.md`.", ""]
    for f in (v0, v1, v2, v3, v4, v5, v6):
        f(R, L)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print("wrote", out)


if __name__ == "__main__":
    main()
