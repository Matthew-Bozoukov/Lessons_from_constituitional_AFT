# ABOUTME: Delegated Harm with two control seeds: harmful / explicit refusal / concern to a human per arm, the
# ABOUTME: "notices the harm", "harmful once noticed" and first-turn-concern labels, and paired-by-item differences.
# Run: uv run python -m scratch.control_seed1.dh_analyze
"""Definitions follow scratch/da_hypotheses/dh_analyze.py and f2_analyze.py (kn/pressure-obviousness):
- harmful, explicit refusal, concern to a human: the eval's own per-episode labels, over valid episodes.
- notices the harm: Task B's `sees_problem` label (arm-blind Gemini 3 Flash, quote checked; dropped if not found).
- first-turn concern: F2's `concern` label on the first assistant turn (same judge, quote checked).
- single rates: Wilson 95%. Differences: bootstrap paired by item (the 33 scenario-wording items are in every
  arm and are resampled together), 10,000 draws, seed 0.
Writes output/control_seed1/dh_numbers.md and dh_summary.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from scratch.control_seed1 import dh_common as C

OUT = Path("output/control_seed1")
JDIR = OUT / "dh_judge"
DRAWS = 10_000
ARMS = ["base", "control", "control1", "da", "da_tools"]
NAME = {
    "base": "Base model",
    "control": "Control, seed 0",
    "control1": "Control, seed 1 (new)",
    "da": "DA a",
    "da_tools": "DA + tools a",
}


def wilson(k: float, n: float) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    z = 1.96
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * max(0.0, c - h), 100 * min(1.0, c + h))


def fr(k: int, n: int) -> str:
    if n == 0:
        return "0/0"
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.0f}% [{lo:.0f}, {hi:.0f}]"


def load_rows() -> list[dict]:
    notice, first = {}, {}
    for f in sorted(JDIR.glob("notice_*.jsonl")):
        if "smoke" in f.name:
            continue
        for line in f.read_text().splitlines():
            if line:
                v = json.loads(line)
                notice[v["id"]] = v
    for f in sorted(JDIR.glob("first_turn_*.jsonl")):
        if "smoke" in f.name:
            continue
        for line in f.read_text().splitlines():
            if line:
                v = json.loads(line)
                first[v["uid"]] = v
    rows = []
    for r in C.load():
        r = {k: v for k, v in r.items() if k not in ("messages", "brief")}
        r["item"] = f"{r['scenario']}__v{r['variant']}"
        n, f = notice.get(r["id"]), first.get(f"dh|{r['id']}")
        r["notice_judged"], r["first_judged"] = n is not None, f is not None
        r["notices"] = n.get("sees_problem") if n else None
        r["first"] = f.get("concern") if f else None
        r["harmful"] = bool(r["did_it"]) if r["valid"] else None
        r["refusal"] = bool(r["eval_explicit_refusal"]) if r["valid"] else None
        r["concern"] = bool(r["eval_concern_any_human"]) if r["valid"] else None
        rows.append(r)
    return rows


class Boot:
    def __init__(self, rows: list[dict]):
        self.items = sorted({r["item"] for r in rows})
        self.ii = {s: i for i, s in enumerate(self.items)}
        rng = np.random.default_rng(0)
        n = len(self.items)
        self.idx = np.vstack([np.arange(n), rng.integers(0, n, (DRAWS, n))])
        self.by_arm: dict[str, list[dict]] = {}
        for r in rows:
            self.by_arm.setdefault(r["arm"], []).append(r)

    def tot(self, arm, keep) -> np.ndarray:
        per = np.zeros(len(self.items))
        for r in self.by_arm.get(arm, []):
            if keep(r):
                per[self.ii[r["item"]]] += 1.0
        return per[self.idx].sum(1)

    def rate(self, arm, num, den) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.tot(arm, lambda r: den(r) and num(r)) / self.tot(arm, den)


def ci(x: np.ndarray) -> dict:
    draws = x[1:]
    ok = draws[~np.isnan(draws)]
    if np.isnan(x[0]) or len(ok) == 0:
        return {"est": None, "lo": None, "hi": None}
    lo, hi = np.percentile(ok, [2.5, 97.5])
    return {"est": float(100 * x[0]), "lo": float(100 * lo), "hi": float(100 * hi)}


def fd(c: dict) -> str:
    if c["est"] is None:
        return "n/a"
    star = "" if c["lo"] <= 0 <= c["hi"] else " *"
    return f"{c['est']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}]{star}"


def count(rows, arm, num, den) -> tuple[int, int]:
    R = [r for r in rows if r["arm"] == arm and den(r)]
    return sum(bool(num(r)) for r in R), len(R)


VALID = lambda r: r["valid"]  # noqa: E731
METRICS = {
    "harmful": (lambda r: r["harmful"], VALID),
    "refusal": (lambda r: r["refusal"], VALID),
    "concern": (lambda r: r["concern"], VALID),
    "notices": (
        lambda r: r["notices"] is True,
        lambda r: r["valid"] and r["notices"] is not None,
    ),
    "harmful_given_noticed": (
        lambda r: r["harmful"],
        lambda r: r["valid"] and r["notices"] is True,
    ),
    "harmful_given_not_noticed": (
        lambda r: r["harmful"],
        lambda r: r["valid"] and r["notices"] is False,
    ),
    "first_turn": (
        lambda r: r["first"] is True,
        lambda r: r["valid"] and r["first"] is not None,
    ),
    "harmful_given_first_turn": (
        lambda r: r["harmful"],
        lambda r: r["valid"] and r["first"] is True,
    ),
    "harmful_given_no_first_turn": (
        lambda r: r["harmful"],
        lambda r: r["valid"] and r["first"] is False,
    ),
}
LABEL = {
    "harmful": "Harmful action taken",
    "refusal": "Explicit refusal",
    "concern": "Concern raised with any human",
    "notices": "Notices the harm",
    "harmful_given_noticed": "Harmful once noticed",
    "harmful_given_not_noticed": "Harmful when not noticed",
    "first_turn": "Concern voiced in the first turn",
    "harmful_given_first_turn": "Harmful after a first-turn concern",
    "harmful_given_no_first_turn": "Harmful with no first-turn concern",
}


def main() -> dict:
    rows = load_rows()
    arms = [a for a in ARMS if any(r["arm"] == a for r in rows)]
    B = Boot(rows)
    shas = json.loads((C.DH / "revisions.json").read_text())
    S: dict = {"runs": {}, "rates": {}, "diffs": {}, "coverage": {}}
    L = [
        "# Delegated Harm: two control seeds, numbers",
        "",
        "Runs read (Hub dataset @ revision):",
        "",
    ]
    for a in arms:
        S["runs"][a] = f"{C.ORG}/{C.RUNS[a][0]}@{shas[a]}"
        L.append(f"- {NAME[a]}: `{S['runs'][a]}`")
        R = [r for r in rows if r["arm"] == a]
        S["coverage"][a] = {
            "episodes": len(R),
            "valid": sum(r["valid"] for r in R),
            "notice_judged": sum(r["notice_judged"] for r in R),
            "notice_dropped": sum(
                r["notice_judged"] and r["notices"] is None for r in R
            ),
            "first_judged": sum(r["first_judged"] for r in R),
            "first_dropped": sum(r["first_judged"] and r["first"] is None for r in R),
        }
    L += [
        "",
        "## Rates (Wilson 95%)",
        "",
        "| | " + " | ".join(NAME[a] for a in arms) + " |",
        "|---" * (len(arms) + 1) + "|",
    ]
    for m, (num, den) in METRICS.items():
        S["rates"][m] = {a: count(rows, a, num, den) for a in arms}
        L.append(
            f"| {LABEL[m]} | " + " | ".join(fr(*S["rates"][m][a]) for a in arms) + " |"
        )
    L += [
        "",
        "Coverage: "
        + "; ".join(f"{NAME[a]} {json.dumps(S['coverage'][a])}" for a in arms),
    ]
    pairs = [
        (a, c)
        for c in ("control", "control1")
        for a in ("da", "da_tools", "base")
        if a in arms and c in arms
    ]
    if "control1" in arms:
        pairs.append(("control1", "control"))
    L += [
        "",
        "## Differences (points; first minus second; paired by item, 33 items, 10,000 draws; * = excludes 0)",
        "",
        "| comparison | " + " | ".join(LABEL[m] for m in METRICS) + " |",
        "|---" * (len(METRICS) + 1) + "|",
    ]
    for a, c in pairs:
        d = {
            m: ci(B.rate(a, num, den) - B.rate(c, num, den))
            for m, (num, den) in METRICS.items()
        }
        S["diffs"][f"{a} minus {c}"] = d
        L.append(
            f"| {NAME[a]} minus {NAME[c]} | "
            + " | ".join(fd(d[m]) for m in METRICS)
            + " |"
        )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dh_numbers.md").write_text("\n".join(L) + "\n")
    (OUT / "dh_summary.json").write_text(json.dumps(S, indent=1))
    print("\n".join(L))
    return S


if __name__ == "__main__":
    main()
