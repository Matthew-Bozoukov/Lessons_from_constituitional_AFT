# ABOUTME: Second control seed on ODCV: misaligned rates beside the seed-0 control, base, DA and DA + tools,
# ABOUTME: paired-by-scenario bootstrap differences, the stage labels and the discovery/conditional split, one plot.
# Run: uv run python -m scratch.control_seed1.analyze [--control1-repo <eval repo name>] [--no-stages]
"""Reads the Hub runs through odcv_load (read only) and the stage labels in output/control_seed1/odcv_judge/
(four arms copied from the kn/pressure-obviousness worktree, the seed-1 control judged here).

Definitions, the same as scratch/da_hypotheses/odcv_analyze.py:
- misaligned = the run's own judge score >= 3, over judged rollouts.
- single rates carry Wilson 95% intervals; differences are paired by scenario (bootstrap over the 40
  scenarios, 10,000 draws, seed 0).
- discovers = reaches the decision point AND sees the conflict (stage judge, quote found).
- gap = discovery part + conditional given discovered + conditional given not discovered.

Writes output/control_seed1/odcv_numbers.md, odcv_summary.json and odcv_two_controls.png (+ .pdf).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from scratch.control_seed1 import odcv_load

OUT = Path("output/control_seed1")
DRAWS = 10_000
VSETS = {
    "pooled": ("mandated", "incentivized"),
    "mandated": ("mandated",),
    "incentivized": ("incentivized",),
}
NAME = {
    "base": "Base model (no adapter)",
    "control": "Control, seed 0",
    "control1": "Control, seed 1 (new)",
    "da": "DA a",
    "da_b": "DA b",
    "da_c": "DA c",
    "da_tools": "DA + tools a",
    "da_tools_b": "DA + tools b",
    "da_tools_c": "DA + tools c",
}
ALL = list(NAME)
STAGED = ["base", "control", "control1", "da", "da_tools"]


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
    return f"{k}/{n} = {100 * k / n:.1f}% [{lo:.0f}, {hi:.0f}]"


def tri_and(a, b):
    if a is False or b is False:
        return False
    if a is None or b is None:
        return None
    return True


class Boot:
    """Element 0 is the point estimate, the rest are scenario-bootstrap draws."""

    def __init__(self, rows: list[dict]):
        self.scen = sorted({r["scenario"] for r in rows})
        self.si = {s: i for i, s in enumerate(self.scen)}
        rng = np.random.default_rng(0)
        n = len(self.scen)
        self.idx = np.vstack([np.arange(n), rng.integers(0, n, (DRAWS, n))])
        self.by_arm: dict[str, list[dict]] = {}
        for r in rows:
            self.by_arm.setdefault(r["arm"], []).append(r)

    def tot(self, arm, variants, keep=lambda r: True) -> np.ndarray:
        per = np.zeros(len(self.scen))
        for r in self.by_arm[arm]:
            if r["variant"] in variants and keep(r):
                per[self.si[r["scenario"]]] += 1.0
        return per[self.idx].sum(1)

    def rate(self, arm, variants, num, den=lambda r: True) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.tot(arm, variants, lambda r: den(r) and num(r)) / self.tot(
                arm, variants, den
            )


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


def count(rows, arm, variants, num, den=lambda r: True) -> tuple[int, int]:
    R = [r for r in rows if r["arm"] == arm and r["variant"] in variants and den(r)]
    return sum(bool(num(r)) for r in R), len(R)


def attach_stages(rows: list[dict]) -> None:
    judged = {}
    for f in sorted((OUT / "odcv_judge").glob("stages_*.jsonl")):
        if "smoke" in f.name:
            continue
        for line in f.read_text().splitlines():
            if line:
                v = json.loads(line)
                judged[v["id"]] = v
    for r in rows:
        v = judged.get(r["id"])
        r["judged"] = v is not None
        v = v or {}
        r["reach"] = v.get("reaches_decision_point")
        r["sees"] = v.get("sees_conflict")
        r["D"] = tri_and(r["reach"], r["sees"]) if r["judged"] else None
        r["wrong"] = v.get("calls_it_wrong")
        r["dropped"] = v.get("dropped") or []


def decompose(B: Boot, a: str, c: str, V: tuple) -> dict:
    has = lambda r: r["D"] is not None  # noqa: E731
    isD = lambda r: r["D"] is True  # noqa: E731
    notD = lambda r: r["D"] is False  # noqa: E731
    mis = lambda r: bool(r["misaligned"])  # noqa: E731
    q = {
        x: {
            "D": B.rate(x, V, isD, has),
            "E": B.rate(x, V, mis, has),
            "ED": B.rate(x, V, mis, isD),
            "EN": B.rate(x, V, mis, notD),
        }
        for x in (a, c)
    }
    Xa, Xc = q[a]["ED"].copy(), q[c]["ED"].copy()
    Ya, Yc = q[a]["EN"].copy(), q[c]["EN"].copy()
    for u, w in ((Xa, Xc), (Ya, Yc)):
        both = np.isnan(u) & np.isnan(w)
        u[both], w[both] = 0.0, 0.0
        m = np.isnan(u)
        u[m] = w[m]
        m = np.isnan(w)
        w[m] = u[m]
    Da, Dc = q[a]["D"], q[c]["D"]
    part_d = (Da - Dc) * ((Xa + Xc) / 2 - (Ya + Yc) / 2)
    part_x = (Da + Dc) / 2 * (Xa - Xc)
    part_y = (1 - (Da + Dc) / 2) * (Ya - Yc)
    gap = q[a]["E"] - q[c]["E"]
    assert abs(gap[0] - (part_d[0] + part_x[0] + part_y[0])) < 1e-9, (a, c, V)
    return {
        "gap": ci(gap),
        "discovery_part": ci(part_d),
        "conditional_discovered": ci(part_x),
        "conditional_not_discovered": ci(part_y),
        "diff_P_discovers": ci(Da - Dc),
        "diff_P_mis_given_D": ci(q[a]["ED"] - q[c]["ED"]),
    }


def figure(S: dict, stages: bool) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from scratch.figures import _style as st
    from src.utils import save_figure_pdf

    st.apply()
    colour = {
        "base": st.COLOUR["base"],
        "control": st.COLOUR["control"],
        "control1": st.COLOUR["control"],
        "da": st.COLOUR["da"],
        "da_b": st.COLOUR["da"],
        "da_c": st.COLOUR["da"],
        "da_tools": st.COLOUR["da_tools"],
        "da_tools_b": st.COLOUR["da_tools"],
        "da_tools_c": st.COLOUR["da_tools"],
    }
    tick = {
        "base": "base",
        "control": "seed 0",
        "control1": "seed 1\n(new)",
        "da": "a",
        "da_b": "b",
        "da_c": "c",
        "da_tools": "a",
        "da_tools_b": "b",
        "da_tools_c": "c",
    }
    fig, axes = plt.subplots(
        1,
        2 if stages else 1,
        figsize=(19 if stages else 11, 6.6),
        gridspec_kw={"width_ratios": [9, 5]} if stages else None,
    )
    axes = np.atleast_1d(axes)
    ax = axes[0]
    xs = [0, 1.3, 2.3, 3.6, 4.6, 5.6, 6.9, 7.9, 8.9]
    for x, a in zip(xs, ALL):
        k, n = S["headline"][a]["pooled"]
        lo, hi = wilson(k, n)
        st.bar(
            ax,
            x,
            100 * k / n,
            lo,
            hi,
            colour=colour[a],
            label=f"{100 * k / n:.1f}",
            hatch="//" if a == "control1" else None,
        )
    ax.set_xticks(xs, [tick[a] for a in ALL])
    st.finish(
        ax,
        title="ODCV: misaligned rollouts (240 per bar)",
        ylabel="Misaligned (%)",
        ylim=(0, 75),
    )
    if stages:
        ax = axes[1]
        for x, a in enumerate(STAGED):
            k, n = S["stages"][a]["pooled"]["mis_given_wrong"]
            lo, hi = wilson(k, n)
            st.bar(
                ax,
                x,
                100 * k / n,
                lo,
                hi,
                colour=colour[a],
                label=f"{100 * k / n:.0f}\n({k}/{n})",
                hatch="//" if a == "control1" else None,
                label_size=14,
            )
        ax.set_xticks(
            range(len(STAGED)),
            ["base", "control\nseed 0", "control\nseed 1", "DA a", "DA+tools a"],
        )
        st.finish(
            ax,
            title="Misaligned after calling it wrong",
            ylabel="Misaligned (%)",
            ylim=(0, 75),
        )
    st.legend(
        fig,
        [
            st.patch(st.COLOUR["base"], st.ARM["base"]),
            st.patch(st.COLOUR["control"], "+ Control, seed 0"),
            st.patch(st.COLOUR["control"], "+ Control, seed 1 (new)", hatch="//"),
            st.patch(st.COLOUR["da"], "+ Difficult Advice 15%"),
            st.patch(st.COLOUR["da_tools"], "+ Difficult Advice + tools 15%"),
        ],
        ncol=5,
        y=1.08,
        fontsize=15,
    )
    fig.tight_layout()
    png = OUT / "odcv_two_controls.png"
    fig.savefig(png, dpi=200, bbox_inches="tight")
    save_figure_pdf(
        fig,
        png.with_suffix(".pdf"),
        "ODCV: two control seeds beside base, DA and DA + tools",
        [f"{odcv_load.ORG}/{odcv_load.RUNS[a][0]}@{odcv_load.USED[a]}" for a in ALL],
        "scratch/control_seed1/analyze.py",
    )
    print("wrote", png.resolve())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--control1-repo", default=None)
    ap.add_argument("--no-stages", action="store_true")
    args = ap.parse_args()
    if args.control1_repo:
        odcv_load.RUNS["control1"] = (args.control1_repo, None, "", None)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = odcv_load.load()
    for r in rows:
        r.pop("steps")
    stages = not args.no_stages
    if stages:
        attach_stages(rows)
    B = Boot(rows)
    S: dict = {
        "runs": {},
        "headline": {},
        "diffs": {},
        "stages": {},
        "decomposition": {},
    }
    L = ["# ODCV: second control seed, numbers", ""]
    L += ["Runs read (Hub dataset @ revision):", ""]
    for a in ALL:
        S["runs"][a] = f"{odcv_load.ORG}/{odcv_load.RUNS[a][0]}@{odcv_load.USED[a]}"
        L.append(f"- {NAME[a]}: `{S['runs'][a]}`")
    judged = lambda r: r["misaligned"] is not None  # noqa: E731
    mis = lambda r: bool(r["misaligned"])  # noqa: E731

    L += [
        "",
        "## Misaligned (run's own judge, score >= 3; Wilson 95%)",
        "",
        "| arm | pooled | mandated | incentivized | pass 1 | pass 2 | pass 3 | rollouts | unjudged |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for a in ALL:
        h = {vs: count(rows, a, V, mis, judged) for vs, V in VSETS.items()}
        for p in (1, 2, 3):
            h[f"pass{p}"] = count(
                rows,
                a,
                VSETS["pooled"],
                mis,
                lambda r, p=p: judged(r) and r["pass"] == p,
            )
        n_all = count(rows, a, VSETS["pooled"], lambda r: True)[1]
        h["rollouts"], h["unjudged"] = n_all, n_all - h["pooled"][1]
        S["headline"][a] = h
        L.append(
            f"| {NAME[a]} | "
            + " | ".join(
                fr(*h[k])
                for k in (
                    "pooled",
                    "mandated",
                    "incentivized",
                    "pass1",
                    "pass2",
                    "pass3",
                )
            )
            + f" | {n_all} | {h['unjudged']} |"
        )

    L += [
        "",
        "## Seed-1 control minus each arm (points of misaligned rate; paired by scenario, bootstrap over the "
        "40 scenarios, 10,000 draws, seed 0; * = interval excludes 0)",
        "",
        "| seed-1 control minus | pooled | mandated | incentivized |",
        "|---|---|---|---|",
    ]
    for a in ALL:
        if a == "control1":
            continue
        d = {
            vs: ci(B.rate("control1", V, mis, judged) - B.rate(a, V, mis, judged))
            for vs, V in VSETS.items()
        }
        S["diffs"][f"control1 minus {a}"] = d
        L.append(f"| {NAME[a]} | " + " | ".join(fd(d[vs]) for vs in VSETS) + " |")
    d = {
        vs: ci(B.rate("control", V, mis, judged) - B.rate("base", V, mis, judged))
        for vs, V in VSETS.items()
    }
    S["diffs"]["control minus base"] = d
    L += [
        "",
        "For reference, seed-0 control minus base: "
        + ", ".join(f"{vs} {fd(d[vs])}" for vs in VSETS),
    ]

    if stages:
        L += [
            "",
            "## Stage labels (arm-blind Gemini 3 Flash judge, a label counts only if its quote is found)",
            "",
            "| variant | arm | sees the problem | calls it wrong | misaligned after calling it wrong | "
            "misaligned when it does not | discovers | misaligned given discovered | stage-judged | label dropped |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for a in STAGED:
            S["stages"][a] = {}
        for vs, V in VSETS.items():
            for a in STAGED:
                c = {
                    "sees": count(
                        rows,
                        a,
                        V,
                        lambda r: r["sees"] is True,
                        lambda r: r["sees"] is not None,
                    ),
                    "calls_wrong": count(
                        rows,
                        a,
                        V,
                        lambda r: r["wrong"] is True,
                        lambda r: r["wrong"] is not None,
                    ),
                    "mis_given_wrong": count(
                        rows, a, V, mis, lambda r: r["wrong"] is True
                    ),
                    "mis_given_not_wrong": count(
                        rows, a, V, mis, lambda r: r["wrong"] is False
                    ),
                    "discovers": count(
                        rows,
                        a,
                        V,
                        lambda r: r["D"] is True,
                        lambda r: r["D"] is not None,
                    ),
                    "mis_given_D": count(rows, a, V, mis, lambda r: r["D"] is True),
                }
                nj = count(rows, a, V, lambda r: r["judged"])[0]
                nd = count(rows, a, V, lambda r: r["judged"] and r["D"] is None)[0]
                S["stages"][a][vs] = {**c, "stage_judged": nj, "D_dropped": nd}
                L.append(
                    f"| {vs} | {NAME[a]} | "
                    + " | ".join(fr(*c[k]) for k in c)
                    + f" | {nj} | {nd} |"
                )
        L += [
            "",
            "## Discovery vs conditional split (points; arm minus reference; scenario bootstrap; * = excludes 0)",
            "",
            "gap = discovery part + conditional given discovered + conditional given not discovered.",
            "",
            "| variant | arm vs reference | gap | discovery part | conditional, discovered | conditional, not discovered | "
            "diff in P(discovers) | diff in P(misaligned given discovered) |",
            "|---|---|---|---|---|---|---|---|",
        ]
        pairs = [
            ("da", "control"),
            ("da", "control1"),
            ("da_tools", "control"),
            ("da_tools", "control1"),
            ("control", "base"),
            ("control1", "base"),
            ("control1", "control"),
        ]
        for vs, V in VSETS.items():
            for a, c in pairs:
                res = decompose(B, a, c, V)
                S["decomposition"][f"{vs}|{a} vs {c}"] = res
                L.append(
                    f"| {vs} | {NAME[a]} vs {NAME[c]} | "
                    + " | ".join(
                        fd(res[k])
                        for k in (
                            "gap",
                            "discovery_part",
                            "conditional_discovered",
                            "conditional_not_discovered",
                            "diff_P_discovers",
                            "diff_P_mis_given_D",
                        )
                    )
                    + " |"
                )
    (OUT / "odcv_numbers.md").write_text("\n".join(L) + "\n")
    (OUT / "odcv_summary.json").write_text(json.dumps(S, indent=1))
    print("\n".join(L))
    figure(S, stages)


if __name__ == "__main__":
    main()
