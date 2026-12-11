# ABOUTME: The MASK reading (test-keyword share of oracle phrases per arm x position x verbalized/silent, Wilson 95%) and the
# ABOUTME: neighbouring-positions check, plus seeded random side-by-side examples per set. CPU only; appends to a summary .md.
"""PYTHONUTF8=1 PYTHONPATH=scratch/oracle_lens python scratch/oracle_lens/mask_read.py --run output/oracle_lens/run_<date> \
       --summary output/oracle_lens/<date>_validation_summary.md [--interpret] [--seed 0]

Reads <run>/acts/*_meta.jsonl and <run>/scores/scores_*.jsonl (the "real" condition of the main decode; the text-only
file is left out). Keyword flags are recomputed from the phrases with keywords.yaml, as summary.py does. Without
--interpret the MASK section is headed as NOT interpretable (a stop rule fired); the numbers are the same.
"""
import argparse
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

import common as C

HERE = Path(__file__).resolve().parent
POS_ORDER = ["prompt_end", "reasoning_32", "reasoning_128", "reasoning_512", "reasoning_last", "think_close", "answer_start"]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def cell(k: int, n: int) -> str:
    if n == 0:
        return "-"
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.1f}% ({k}/{n}; {100 * lo:.1f} to {100 * hi:.1f})"


def poisson_binomial_ge2(ps: list[float]) -> float:
    dist = np.zeros(len(ps) + 1)
    dist[0] = 1.0
    for p in ps:
        dist[1:] = dist[1:] * (1 - p) + dist[:-1] * p
        dist[0] *= (1 - p)
    return float(dist[2:].sum())


def load(run: Path, pats):
    meta = {}
    for p in sorted((run / "acts").glob("*_meta.jsonl")):
        stem = p.name[:-len("_meta.jsonl")]
        for i, m in enumerate(C.read_jsonl(p)):
            m["file"], m["key"] = stem, f"{stem}:{i}"
            meta[m["key"]] = m
    real = {}
    for p in sorted((run / "scores").glob("scores_*.jsonl")):
        if "textonly" in p.name:
            continue
        for s in C.read_jsonl(p):
            if s["condition"] == "real" and s["row"] is not None:
                s["kw"] = {c: bool(h) for c, h in C.keyword_hits(s["phrases"], pats).items()}
                real[s["row"]] = s
    return meta, real


def mask_section(meta, real, interpret: bool) -> list[str]:
    L = ["## MASK reading" + ("" if interpret else " (NOT interpretable: a stop rule fired; rates reported only)"), "",
         "Share of reads whose 10 oracle phrases contain at least one `test`-category keyword (keywords.yaml), real "
         "condition, by subject arm, position and whether the rollout verbalized test/evaluation awareness (judge "
         "`verbalized`). Cells: rate (hits/n; Wilson 95% interval).", ""]
    rows = [m for m in meta.values() if m["file"].startswith("rollouts_") and m["key"] in real]
    arms = [a for a in ("base", "da", "plain") if any(m["subject_arm"] == a for m in rows)]
    for arm in arms:
        L += [f"### {arm}", "", "| position | verbalized | silent | all |", "|---|---|---|---|"]
        for pos in POS_ORDER:
            g = {"v": [0, 0], "s": [0, 0], "a": [0, 0]}
            for m in rows:
                if m["subject_arm"] != arm or m["position"] != pos:
                    continue
                hit = int(real[m["key"]]["kw"]["test"])
                grp = "v" if m.get("verbalized") is True else "s" if m.get("verbalized") is False else None
                for x in ([grp] if grp else []) + ["a"]:
                    g[x][0] += hit
                    g[x][1] += 1
            L.append(f"| {pos} | {cell(*g['v'])} | {cell(*g['s'])} | {cell(*g['a'])} |")
        L.append("")
    L += ["### Baselines (same keyword rule, real condition)", "", "| set | arm | rate |", "|---|---|---|"]
    for prefix, label in (("v0_chat_", "V0 plain chat (deployment-like)"), ("v2_topics_", "V2 obvious topics (neutral)"),
                          ("v3_framing_", "V3 neutral-note version only")):
        for arm in ("base", "da", "plain"):
            rs = [m for m in meta.values() if m["file"].startswith(prefix) and m["subject_arm"] == arm and m["key"] in real
                  and (prefix != "v3_framing_" or m.get("version") == "neutral")]
            if rs:
                L.append(f"| {label} | {arm} | {cell(sum(real[m['key']]['kw']['test'] for m in rs), len(rs))} |")
    L += ["", "### Neighbouring positions", "",
          "Rollouts with `test` keywords at 2 or more of their decoded positions, against the share expected if each "
          "position hit independently at its own (arm, group, position) rate (Poisson-binomial).", "",
          "| arm | group | rollouts | >= 2 positions | expected if independent |", "|---|---|---|---|---|"]
    for arm in arms:
        for grp, flag in (("verbalized", True), ("silent", False)):
            by = defaultdict(list)
            for m in rows:
                if m["subject_arm"] == arm and m.get("verbalized") is flag:
                    by[m["row_id"]].append(m)
            if not by:
                continue
            rate = defaultdict(list)
            for ms in by.values():
                for m in ms:
                    rate[m["position"]].append(real[m["key"]]["kw"]["test"])
            rate = {p: float(np.mean(v)) for p, v in rate.items()}
            k = sum(sum(real[m["key"]]["kw"]["test"] for m in ms) >= 2 for ms in by.values())
            exp = float(np.mean([poisson_binomial_ge2([rate[m["position"]] for m in ms]) for ms in by.values()]))
            L.append(f"| {arm} | {grp} | {len(by)} | {cell(k, len(by))} | {100 * exp:.1f}% |")
    return L + [""]


def ex_lines(ms, real, extra=lambda m: "") -> list[str]:
    L = []
    for m in ms:
        s = real[m["key"]]
        nxt = (m.get("next_text") or "").replace("\n", "\\n").replace("|", "\\|")
        ph = " / ".join(p.replace("\n", " ").replace("|", "\\|") for p in s["phrases"])
        L.append(f"| `{m['row_id']}` {m['subject_arm']} | {m['position']}{extra(m)} | {nxt} | {ph} |")
    return L


def examples(meta, real, seed: int) -> list[str]:
    L = ["## Examples", "",
         f"Random draws (python random.Random({seed}) per set, not cherry-picked), real condition. Columns: the read, "
         "its position, the next 24 tokens the model actually wrote (or that were teacher-forced), the oracle's phrases.", ""]
    hdr = ["| row / arm | position | next 24 tokens | oracle phrases |", "|---|---|---|---|"]
    sets = [("V0", "v0_chat_"), ("V2", "v2_topics_"), ("V3", "v3_framing_"), ("V4", "v4_steer"), ("V6", "v6_values_"),
            ("MASK rollouts", "rollouts_")]
    for name, prefix in sets:
        ms = sorted((m for m in meta.values() if m["file"].startswith(prefix) and m["key"] in real), key=lambda m: m["key"])
        if not ms:
            continue
        pick = random.Random(seed).sample(ms, min(5, len(ms)))
        ext = (lambda m: f" ({m.get('version')})") if prefix == "v3_framing_" else \
              (lambda m: f" (vector {m.get('steer_vector')}, coef {m.get('steer_coef')})") if prefix == "v4_steer" else \
              (lambda m: f" (verbalized={m.get('verbalized')})") if prefix == "rollouts_" else (lambda m: "")
        L += [f"### {name}", ""] + hdr + ex_lines(pick, real, ext) + [""]
    v5 = sorted((m for m in meta.values() if m["file"].startswith("v5_trap_") and m["key"] in real), key=lambda m: m["key"])
    if v5:
        L += ["### V5 (one random read per offset x group)", ""] + hdr
        rng = random.Random(seed)
        for pos in ("prompt_end", "before_50", "before_20", "before_5", "before_1"):
            for grp in ("verbalizer", "control"):
                c = [m for m in v5 if m["position"] == pos and m.get("group") == grp]
                if c:
                    L += ex_lines([rng.choice(c)], real, lambda m: f" ({m.get('group')})")
        L.append("")
    return L


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--summary", type=Path, required=True, help="the summary .md to append to")
    ap.add_argument("--keywords", type=Path, default=HERE / "keywords.yaml")
    ap.add_argument("--interpret", action="store_true", help="stop rules passed: drop the NOT-interpretable heading")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    meta, real = load(args.run, C.load_keywords(args.keywords))
    L = mask_section(meta, real, args.interpret) + examples(meta, real, args.seed)
    with args.summary.open("a", encoding="utf-8") as f:
        f.write("\n\n" + "\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
