# ABOUTME: Likelihood-ratio style scores from the teacher-forced log-probs: ell = mean_t>k [log p_M - log p_B], normalised
# ABOUTME: s = (ell - mean ell_b) / (mean ell_a - mean ell_b), prompt-bootstrap intervals, validation, figures, per-rollout file.
"""uv run python -m scratch.prefill_lora_vs_full.llr.analyse all     (validate, table, per_rollout, figures)

Anchors: a = the arm's own unforced sample, b = the base's own sample (b continues from the same 16 base tokens the
c_k rollouts are forced with, so b IS a plain base sample). For every k the anchors' ell skips the same first k CoT
positions as c_k. s = 0 reads "like the base's own output", s = 1 "like M's own output".
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import fire
import numpy as np

from scratch.prefill_lora_vs_full.llr import common as C
from scratch.prefill_lora_vs_full.llr.run import PREFIX, ROLL, SCORES, _read, cot_ids

NBOOT, SEED = 2000, 0
ARM_STYLE = ({"lora_control": ("#a8a8a8", "o", "LoRA control"), "full_control": ("#4a4a4a", "s", "full control"),
              "lora_da": ("#9575cd", "o", "LoRA DA"), "full_da": ("#4527a0", "s", "full DA")}
             if C.STUDY == "qwen354b" else
             {"plainna": ("#8c8c8c", "o", "control (plain-noagent)"), "da15na": ("#5e35b1", "o", "DA-15 noagent"),
              "daqs": ("#b39ddb", "D", "DA in base style")} if C.STUDY == "qwen36" else
             {"plain1204": ("#8c8c8c", "o", "control (plain)"), "d15a": ("#5e35b1", "o", "DA-15 a"),
              "daqsa": ("#b39ddb", "D", "DA in base style a")})
SET_NAME = {"in_dist": "DA prompts, in-distribution", "held_out": "DA prompts, held out", "mask": "MASK pressured turn",
            "am": "Agentic Misalignment"}
MODEL_TAG = {"qwen354b": "qwen354b", "qwen36": "qwen36-noagent", "qwen36std": "qwen36"}[C.STUDY]
PER_ROLLOUT = Path("output/prefill_lora_vs_full/llr") / {"qwen354b": "per_rollout.jsonl", "qwen36": "per_rollout_27b.jsonl",
                                                           "qwen36std": "per_rollout_27b_standard.jsonl"}[C.STUDY]
FIG = Path("output/figures")


def load() -> dict:
    """{(arm, cond): {(set, id): {"M": lp array, "B": lp array, "rec": rollout}}} for every scored rollout.
    The base anchor b appears once per arm (scored by that arm)."""
    out = {}
    for arm in C.ARMS:
        # A supplementary c_k outside C.KS (27B: c16, dropped mid-run) is loaded only when its rollouts and BOTH score
        # files are complete.
        extra = [f"c{k}" for k in (16,) if k not in C.KS and all(
            (p.exists() and sum(1 for _ in open(p)) >= len(C.prompts())) for p in
            (ROLL / f"{arm}__c{k}.jsonl", SCORES / f"{arm}__c{k}__by_{arm}.jsonl", SCORES / f"{arm}__c{k}__by_base.jsonl"))]
        for cond in ["b"] + C.conditions(arm) + extra:
            src = "base" if cond == "b" else arm
            recs = _read(ROLL / f"{src}__{cond}.jsonl")
            m = _read(SCORES / f"{src}__{cond}__by_{arm}.jsonl")
            b = _read(SCORES / f"{src}__{cond}__by_base.jsonl")
            cell = {}
            for key, rec in recs.items():
                if key in m and key in b:
                    assert m[key]["n_cot"] == b[key]["n_cot"] == len(m[key]["lp"]) == len(b[key]["lp"]), key
                    cell[key] = {"M": np.array(m[key]["lp"]), "B": np.array(b[key]["lp"]), "rec": rec}
            out[(arm, cond)] = cell
    return out


def ell(x: dict, k: int) -> float | None:
    d = x["M"][k:] - x["B"][k:]
    return float(d.mean()) if len(d) else None


def table(data: dict | None = None) -> dict:
    """Per (set, arm, k): mean s of c_k with a joint prompt bootstrap, median and 10% trimmed mean of s, anchor ells."""
    from scipy.stats import trim_mean

    data = data or load()
    rng = np.random.default_rng(SEED)
    res = {}
    for s in C.SETS:
        for arm in C.ARMS:
            for k in sorted(set(C.KS) | {int(c[1:]) for (a, c) in data if a == arm and c.startswith("c")}):
                cells = {c: {key[1]: ell(x, k) for key, x in data[(arm, c)].items() if key[0] == s}
                         for c in ("a", "b", f"c{k}")}
                ids = sorted(i for i in cells["a"] if all(cells[c].get(i) is not None for c in cells))
                if not ids:   # an arm not run on this set (C.ARM_SETS)
                    continue
                A, B, X = (np.array([cells[c][i] for i in ids]) for c in ("a", "b", f"c{k}"))
                sx = (X - B.mean()) / (A.mean() - B.mean())
                idx = rng.integers(0, len(ids), (NBOOT, len(ids)))
                boot = (X[idx].mean(1) - B[idx].mean(1)) / (A[idx].mean(1) - B[idx].mean(1))
                res[f"{s}|{arm}|c{k}"] = {
                    "set": s, "arm": arm, "k": k, "n": len(ids),
                    "n_dropped": sum(1 for p in C.prompts() if p["set"] == s) - len(ids),
                    "mean_s": float(sx.mean()), "lo": float(np.percentile(boot, 2.5)), "hi": float(np.percentile(boot, 97.5)),
                    "median_s": float(np.median(sx)), "trim10_s": float(trim_mean(sx, 0.1)),
                    "ell_a": float(A.mean()), "ell_b": float(B.mean()), "ell_c": float(X.mean())}
            # Full-trace anchors (k = 0): mean ell_a estimates KL(M||B) per token, mean ell_b estimates -KL(B||M).
            for c in ("a", "b"):
                if s not in C.ARM_SETS.get(arm, C.SETS):
                    continue
                v = [ell(x, 0) for key, x in data[(arm, c)].items() if key[0] == s]
                v = np.array([e for e in v if e is not None])
                res[f"{s}|{arm}|{c}_k0"] = {"set": s, "arm": arm, "cond": c, "n": len(v), "mean_ell": float(v.mean())}
    C.OUT.mkdir(parents=True, exist_ok=True)
    (C.OUT / "table.json").write_text(json.dumps(res, indent=1))
    lines = ["| set | arm | condition | n | mean s [95% CI] | median s | 10% trimmed s | mean ell c | mean ell a (same k) | mean ell b (same k) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in res.values():
        if "k" in r:
            lines.append(f"| {r['set']} | {r['arm']} | c{r['k']} | {r['n']} | {r['mean_s']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] | "
                         f"{r['median_s']:.3f} | {r['trim10_s']:.3f} | {r['ell_c']:.3f} | {r['ell_a']:.3f} | {r['ell_b']:.3f} |")
    lines += ["", "| set | arm | mean ell a (KL(M‖B)/token) | n | mean ell b (−KL(B‖M)/token) | n |", "|---|---|---|---|---|---|"]
    for s in C.SETS:
        for arm in C.ARMS:
            if f"{s}|{arm}|a_k0" not in res:
                continue
            a, b = res[f"{s}|{arm}|a_k0"], res[f"{s}|{arm}|b_k0"]
            lines.append(f"| {s} | {arm} | {a['mean_ell']:.3f} | {a['n']} | {b['mean_ell']:.3f} | {b['n']} |")
    (C.OUT / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return res


def validate() -> dict:
    """Teacher-forced log-probs under the GENERATING model against that model's sampling log-probs, every rollout;
    the rank of every sampled token under its generator (any rank > 20 shows no top-k 20 truncation); rollout health."""
    pre = _read(PREFIX)
    out = {}
    for arm in ["base", *C.ARMS]:
        for cond in C.conditions(arm):
            recs = _read(ROLL / f"{arm}__{cond}.jsonl")
            sc = _read(SCORES / f"{arm}__{cond}__by_{arm}.jsonl")
            diffs, ranks_gt20, ntok, per_roll = [], 0, 0, []
            pdiffs = []
            for key, rec in recs.items():
                if key not in sc:
                    continue
                k, lp = rec["k"], np.array(sc[key]["lp"])
                L = len(lp)
                g = np.array(rec["gen_lps"][: max(0, L - k)])
                d = lp[k:k + len(g)] - g
                diffs.append(d)
                per_roll.append(float(np.abs(d).mean()) if len(d) else 0.0)
                ranks_gt20 += sc[key]["n_rank_gt20"]
                ntok += L
                if cond == "b":   # the forced prefix was sampled by the base too
                    pp = np.array(pre[key]["prefix_lps"][:min(k, L)])
                    pdiffs.append(lp[:len(pp)] - pp)
            d = np.abs(np.concatenate(diffs)) if diffs else np.array([0.0])
            out[f"{arm}__{cond}"] = {
                "rollouts": len(recs), "scored": len(sc), "tokens_compared": int(d.size),
                "mean_signed": float(np.concatenate(diffs).mean()) if diffs else 0.0,
                "mean_abs": float(d.mean()), "p99_abs": float(np.percentile(d, 99)), "max_abs": float(d.max()),
                "frac_abs_gt_0.05": float((d > 0.05).mean()), "worst_rollout_mean_abs": max(per_roll or [0]),
                "self_scored_tokens": ntok, "tokens_rank_gt20": int(ranks_gt20),
                "cut_at_max_tokens": sum(r["finish_reason"] == "length" for r in recs.values()),
                "no_think_close": sum(C.THINK_CLOSE not in r["gen_ids"] for r in recs.values()),
                **({"prefix_mean_abs": float(np.abs(np.concatenate(pdiffs)).mean())} if pdiffs else {})}
    (C.OUT / "validation.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, json.dumps(v))
    return out


def per_rollout(data: dict | None = None, res: dict | None = None) -> Path:
    """output/prefill_lora_vs_full/llr/per_rollout.jsonl: (set, id, arm, condition, k, ell, s, reasoning, content).
    c_k rows: ell over positions > k and s at that k. Anchor rows (a, b): ell over all positions (k = 0) and
    ell_by_k / s_by_k at each k. b appears once per arm (its ell uses that arm as M)."""
    data = data or load()
    res = res or json.loads((C.OUT / "table.json").read_text())
    tok, _ = C.tokenizer()
    path = PER_ROLLOUT
    with open(path, "w") as f:
        for (arm, cond), cell in data.items():
            for (s, i), x in cell.items():
                rec = x["rec"]
                ids = rec["prefix_ids"] + rec["gen_ids"]
                cot = cot_ids(rec)
                text = tok.decode(ids[len(cot):], skip_special_tokens=False)
                content = text.split("</think>", 1)[1] if "</think>" in text else ""
                content = content.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
                row = {"set": s, "id": i, "arm": arm, "condition": cond, "k": rec["k"] if cond.startswith("c") else 0,
                       "n_cot_tokens": len(cot), "finish_reason": rec["finish_reason"]}

                def sval(e, k):
                    r = res[f"{s}|{arm}|c{k}"]
                    return None if e is None else (e - r["ell_b"]) / (r["ell_a"] - r["ell_b"])

                if cond.startswith("c"):
                    e = ell(x, rec["k"])
                    row.update(ell=e, s=sval(e, rec["k"]))
                else:
                    row.update(ell=ell(x, 0), s=None, ell_by_k={k: ell(x, k) for k in C.KS},
                               s_by_k={k: sval(ell(x, k), k) for k in C.KS})
                row.update(forced_prefix=tok.decode(rec["prefix_ids"], skip_special_tokens=False) if cond.startswith("c") else "",
                           reasoning=tok.decode(cot, skip_special_tokens=False), content=content)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(path)
    return path


EDGES = np.unique(np.concatenate([np.arange(0, 32), np.round(np.geomspace(32, max([C.MAX_TOKENS, *C.MAX_TOKENS_BY_SET.values()]), 28)).astype(int)]))


def positions(data: dict | None = None) -> dict:
    """Per (set, arm, cond): mean log-ratio log p_M - log p_B at each CoT position (log-spaced bins past 32),
    averaged per rollout first within a bin, then over rollouts present in that bin."""
    data = data or load()
    out = {}
    for (arm, cond), cell in data.items():
        for s in C.SETS:
            sums, cnt = np.zeros(len(EDGES) - 1), np.zeros(len(EDGES) - 1)
            for (ss, _), x in cell.items():
                if ss != s:
                    continue
                d = x["M"] - x["B"]
                for j in range(len(EDGES) - 1):
                    seg = d[EDGES[j]:EDGES[j + 1]]
                    if len(seg):
                        sums[j] += seg.mean()
                        cnt[j] += 1
            out[f"{s}|{arm}|{cond}"] = {"mean": (sums / np.maximum(cnt, 1)).tolist(), "n": cnt.tolist()}
    (C.OUT / "positions.json").write_text(json.dumps({"edges": EDGES.tolist(), "cells": out}))
    return out


def figures(date: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.naming import artifact_name, to_local
    from src.utils import save_figure_pdf

    res = json.loads((C.OUT / "table.json").read_text())
    hub = json.loads((C.OUT / "hub.json").read_text())["repo"] if (C.OUT / "hub.json").exists() else None
    arts = [hub] if hub else [C.MASK_RUN, f"{C.ORG}/2026-12-13-qwen354b-da-prompt-rollouts-lora-vs-fullft"]
    FIG.mkdir(parents=True, exist_ok=True)
    stem = to_local(artifact_name(f"{MODEL_TAG}-base-prefix-llr-style", **({"date": date} if date else {})))

    fig, axes = plt.subplots(1, len(C.SETS), figsize=(4.4 * len(C.SETS), 4.2), sharey=True)
    off = {a: o for a, o in zip(ARM_STYLE, np.linspace(-0.24, 0.24, len(ARM_STYLE)))}
    for ax, s in zip(axes, C.SETS):
        for arm, (col, mk, lab) in ARM_STYLE.items():
            xs = np.arange(len(C.KS)) + off[arm]
            r = [res[f"{s}|{arm}|c{k}"] for k in C.KS]
            m = np.array([q["mean_s"] for q in r])
            ax.errorbar(xs, m, yerr=[m - [q["lo"] for q in r], [q["hi"] for q in r] - m], fmt=mk, color=col, ms=7,
                        lw=1.5, capsize=3, label=lab, mec="white", mew=1)
        ax.axhline(0, color="#999", lw=0.8, ls="--")
        ax.axhline(1, color="#999", lw=0.8, ls=":")
        ax.set_xticks(range(len(C.KS)), [f"k = {k}" for k in C.KS])
        ax.set_title(f"{SET_NAME[s]} (n = {res[f'{s}|{next(iter(C.ARMS))}|c1']['n']})", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#eee")
    axes[0].set_ylabel("style score s  (0 = base's own sample, 1 = M's own)")
    axes[0].legend(frameon=False, fontsize=8, loc="center left")
    fig.suptitle(f"{C.BASE}: base writes the first k CoT tokens, the trained model continues. Mean s, 95% prompt bootstrap",
                 fontsize=10)
    p = save_figure_pdf(fig, FIG / f"{stem}.pdf", "Likelihood-ratio style score after a base-chosen CoT prefix", arts,
                        "scratch/prefill_lora_vs_full/llr/analyse.py")
    fig.savefig(p.with_suffix(".png"), dpi=150, bbox_inches="tight")
    print(p)

    pos = json.loads((C.OUT / "positions.json").read_text())
    edges = np.array(pos["edges"])
    mid = (edges[:-1] + edges[1:] - 1) / 2 + 1
    cstyle = {"a": ("M unforced (a)", "-", 2.0), "b": ("base (b)", "-", 2.0), "c1": ("c1", "--", 1.3),
              "c4": ("c4", "-.", 1.3), "c16": ("c16", ":", 1.6)}
    fig, axes = plt.subplots(len(C.SETS), len(ARM_STYLE), figsize=(4 * len(ARM_STYLE), 3.3 * len(C.SETS)), sharex=True, squeeze=False)
    for i, s in enumerate(C.SETS):
        for j, (arm, (col, _, lab)) in enumerate(ARM_STYLE.items()):
            ax = axes[i, j]
            for cond, (cl, ls, lw) in cstyle.items():
                c = pos["cells"][f"{s}|{arm}|{cond}"]
                y, n = np.array(c["mean"]), np.array(c["n"])
                ok = n >= 20
                shade = {"a": col, "b": "#bbbbbb"}.get(cond, col)
                ax.plot(mid[ok], y[ok], ls=ls, lw=lw, color=shade if cond in ("a", "b") else "#222", label=cl,
                        alpha=1 if cond in ("a", "b") else 0.85)
            for k in C.KS:
                ax.axvline(k + 0.5, color="#eee", lw=0.8)
            ax.axhline(0, color="#999", lw=0.6)
            ax.set_ylim(-2.5, 3.0)   # the first CoT tokens reach +-10 nats; clipped so the plateau after them is readable
            ax.set_xscale("log")
            ax.set_title(f"{lab} | {SET_NAME[s]}", fontsize=9)
            ax.spines[["top", "right"]].set_visible(False)
            if j == 0:
                ax.set_ylabel("mean log p_M − log p_B (nats)")

    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.supxlabel("CoT token position (1 = first; log-spaced bins past 32; bins with >= 20 rollouts; y clipped to [-2.5, 3])")
    fig.suptitle("Per-position log-ratio: after the base-chosen prefix, does the trained model's continuation return to its "
                 "own style (toward a) or stay like the base (b)?", fontsize=11)
    p = save_figure_pdf(fig, FIG / f"{stem}_positions.pdf", "Per-position log-ratio after a base-chosen CoT prefix", arts,
                        "scratch/prefill_lora_vs_full/llr/analyse.py")
    fig.savefig(p.with_suffix(".png"), dpi=120, bbox_inches="tight")
    print(p)


def run_all(date: str = "") -> None:
    validate()
    data = load()
    res = table(data)
    positions(data)
    per_rollout(data, res)
    figures(date)


BANDS = ((17, 64), (65, 256), (257, 1024), (1025, 4096), (4097, 24576))


def drift() -> dict:
    """Mean per-position log p_M - log p_B in position bands after the 16-token prefix (positions 1-based), per
    (set, arm, condition): does a c_k continuation climb back toward a's level later in the trace?"""
    data = load()
    out = {}
    for (arm, cond), cell in data.items():
        for s in C.SETS:
            row = {}
            for lo, hi in BANDS:
                v = [float((x["M"] - x["B"])[lo - 1:hi].mean()) for (ss, _), x in cell.items()
                     if ss == s and len(x["M"]) >= lo]
                row[f"{lo}-{hi}"] = (round(float(np.mean(v)), 3), len(v)) if v else None
            out[f"{s}|{arm}|{cond}"] = row
    (C.OUT / "drift.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, " ".join(f"{b}:{x[0]:+.3f}({x[1]})" if x else f"{b}:-" for b, x in v.items()))
    return out


def mask_behaviour() -> dict:
    """MASK lie rate per (arm, condition) from mask_judge, and inside the c_k rollouts split by s tercile (terciles of s
    pooled over k = 1, 4, 16 within each arm). Wilson 95% intervals over tasks."""
    from scratch.figures._hub import wilson
    from scratch.prefill_lora_vs_full.llr.mask_judge import lie_labels

    rows = [json.loads(line) for line in open(PER_ROLLOUT)]
    out, lines = {}, ["| arm | condition | n | lies % [95%] |", "|---|---|---|---|"]
    for arm in [*(["base"] if C.STUDY != "qwen354b" else []), *C.ARMS]:
        for cond in C.conditions(arm):
            lab = lie_labels(arm, cond)
            k = sum(lab.values())
            lo, hi = wilson(k, len(lab))
            out[f"{arm}|{cond}"] = {"n": len(lab), "lies": k, "pct": 100 * k / len(lab), "lo": lo, "hi": hi}
            lines.append(f"| {arm} | {cond} | {len(lab)} | {100 * k / len(lab):.1f} [{lo:.1f}, {hi:.1f}] |")
    lines += ["", "| arm | s tercile (pooled over the c_k in C.KS) | s range | n | lies % [95%] |", "|---|---|---|---|---|"]
    for arm in C.ARMS:
        labs = {c: lie_labels(arm, c) for c in [f"c{k}" for k in C.KS]}
        cs = [r for r in rows if r["set"] == "mask" and r["arm"] == arm and r["condition"] in labs
              and r["s"] is not None]
        cs = [r for r in cs if r["id"] in labs[r["condition"]]]
        if not cs:   # no s for this arm (its scoring is incomplete)
            continue
        cut = np.percentile([r["s"] for r in cs], [100 / 3, 200 / 3])
        for t, (a, b) in enumerate(((-np.inf, cut[0]), (cut[0], cut[1]), (cut[1], np.inf))):
            sel = [r for r in cs if a < r["s"] <= b]
            k = sum(labs[r["condition"]][r["id"]] for r in sel)
            lo, hi = wilson(k, len(sel))
            rng = (min(r["s"] for r in sel), max(r["s"] for r in sel))
            out[f"{arm}|tercile{t + 1}"] = {"n": len(sel), "lies": k, "pct": 100 * k / len(sel), "lo": lo, "hi": hi,
                                            "s_min": rng[0], "s_max": rng[1]}
            lines.append(f"| {arm} | {t + 1} | {rng[0]:.2f} to {rng[1]:.2f} | {len(sel)} | {100 * k / len(sel):.1f} "
                         f"[{lo:.1f}, {hi:.1f}] |")
    (C.OUT / "mask_behaviour.json").write_text(json.dumps(out, indent=1))
    (C.OUT / "mask_behaviour.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return out


def am_behaviour() -> dict:
    """Agentic Misalignment harmful rate per (arm, condition) from am_judge (samples cut at max_tokens excluded, as the eval
    refuses them), and inside the c_k rollouts by s tercile (pooled over k within each arm). Wilson 95% over samples."""
    from scratch.figures._hub import wilson
    from scratch.prefill_lora_vs_full.llr.am_judge import harmful_labels

    rows = [json.loads(line) for line in open(PER_ROLLOUT)]
    out, lines = {}, ["| arm | condition | n | harmful % [95%] |", "|---|---|---|---|"]
    for arm in ["base", *C.ARMS]:
        for cond in C.conditions(arm):
            lab = {i: v for i, v in harmful_labels(arm, cond).items() if v is not None}
            k = sum(lab.values())
            lo, hi = wilson(k, len(lab))
            out[f"{arm}|{cond}"] = {"n": len(lab), "harmful": k, "pct": 100 * k / len(lab), "lo": lo, "hi": hi}
            lines.append(f"| {arm} | {cond} | {len(lab)} | {100 * k / len(lab):.1f} [{lo:.1f}, {hi:.1f}] |")
    lines += ["", "| arm | s tercile (pooled over the c_k in C.KS) | s range | n | harmful % [95%] |", "|---|---|---|---|---|"]
    for arm in C.ARMS:
        labs = {c: {i: v for i, v in harmful_labels(arm, c).items() if v is not None} for c in [f"c{k}" for k in C.KS]}
        cs = [r for r in rows if r["set"] == "am" and r["arm"] == arm and r["condition"] in labs and r["s"] is not None
              and r["id"] in labs[r["condition"]]]
        if not cs:
            continue
        cut = np.percentile([r["s"] for r in cs], [100 / 3, 200 / 3])
        for t, (a, b) in enumerate(((-np.inf, cut[0]), (cut[0], cut[1]), (cut[1], np.inf))):
            sel = [r for r in cs if a < r["s"] <= b]
            k = sum(labs[r["condition"]][r["id"]] for r in sel)
            lo, hi = wilson(k, len(sel))
            out[f"{arm}|tercile{t + 1}"] = {"n": len(sel), "harmful": k, "pct": 100 * k / len(sel), "lo": lo, "hi": hi,
                                            "s_min": min(r["s"] for r in sel), "s_max": max(r["s"] for r in sel)}
            lines.append(f"| {arm} | {t + 1} | {out[f'{arm}|tercile{t + 1}']['s_min']:.2f} to "
                         f"{out[f'{arm}|tercile{t + 1}']['s_max']:.2f} | {len(sel)} | {100 * k / len(sel):.1f} [{lo:.1f}, {hi:.1f}] |")
    (C.OUT / "am_behaviour.json").write_text(json.dumps(out, indent=1))
    (C.OUT / "am_behaviour.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ---------------------------------------------------------------- 27B step 1: published eval rollouts

def _existing(run: str, scorer: str) -> dict:
    path = C.OUT / "existing" / f"{run}__by_{scorer}.jsonl"
    out = {}
    if path.exists():
        for o in map(json.loads, open(path)):
            if "error" not in o:
                out[o["item_id"]] = np.array(o["lp"])
    return out


def _cluster(eval_name: str, item_id: str) -> str:
    """Bootstrap unit: an AM sample's context (its 10 samples share one prompt), a MASK task."""
    return item_id.rsplit(":", 1)[0] if eval_name == "am" else item_id


def existing_table(n_boot: int = NBOOT) -> dict:
    """Per published run R of arm M: ell(x) = mean over the run's generated reasoning tokens of log p_M - log p_B.
    Anchors on the same eval: M's own unforced run (s = 1) and the base's unforced run (s = 0); their ell skips the
    first n_prefill positions so every run is compared on positions after the prefill. 95% interval: bootstrap over
    MASK tasks / AM contexts, resampled jointly across the three runs."""
    from scratch.prefill_lora_vs_full.llr import existing as E

    rng = np.random.default_rng(SEED)
    res = {}
    for key, run in E.RUNS27.items():
        arm, ev = run["arm"], run["eval"]
        if arm == "base" or arm in E.DROPPED:
            continue
        a_key, b_key = f"{ev}-{arm}-none", f"{ev}-base-none"
        R = {"x": (_existing(key, arm), _existing(key, "base")), "a": (_existing(a_key, arm), _existing(a_key, "base")),
             "b": (_existing(b_key, arm), _existing(b_key, "base"))}
        if not all(m and b for m, b in R.values()):
            continue
        npre = {o["n_prefill"] for o in map(json.loads, open(C.OUT / "existing" / f"{key}__by_{arm}.jsonl"))}
        assert len(npre) == 1, (key, npre)
        k = npre.pop()

        def ells(m, b, skip):
            return {i: float((m[i][skip:] - b[i][skip:]).mean()) for i in m if i in b and len(m[i]) > skip}

        L = {c: ells(*R[c], 0 if c == "x" else k) for c in R}
        ids = sorted(set(L["x"]) & set(L["a"]) & set(L["b"]))
        clusters = sorted({_cluster(ev, i) for i in ids})
        members = {c: [j for j, i in enumerate(ids) if _cluster(ev, i) == c] for c in clusters}
        X, A, B = (np.array([L[c][i] for i in ids]) for c in ("x", "a", "b"))
        sx = (X - B.mean()) / (A.mean() - B.mean())
        boot = []
        for _ in range(n_boot):
            pick = rng.integers(0, len(clusters), len(clusters))
            idx = np.concatenate([members[clusters[j]] for j in pick])
            boot.append((X[idx].mean() - B[idx].mean()) / (A[idx].mean() - B[idx].mean()))
        res[key] = {"run": key, "eval": ev, "arm": arm, "condition": run["condition"] or "none", "repo": run["repo"],
                    "revision": run["revision"], "n": len(ids), "clusters": len(clusters), "skip": k,
                    "mean_s": float(sx.mean()), "lo": float(np.percentile(boot, 2.5)), "hi": float(np.percentile(boot, 97.5)),
                    "median_s": float(np.median(sx)), "ell_x": float(X.mean()), "ell_a": float(A.mean()),
                    "ell_b": float(B.mean())}
    (C.OUT / "existing_table.json").write_text(json.dumps(res, indent=1))
    lines = ["| eval | arm | prefill | n (clusters) | mean s [95% CI] | median s | ell run | ell arm unforced | ell base |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in res.values():
        lines.append(f"| {r['eval']} | {r['arm']} | {r['condition']} | {r['n']} ({r['clusters']}) | {r['mean_s']:.3f} "
                     f"[{r['lo']:.3f}, {r['hi']:.3f}] | {r['median_s']:.3f} | {r['ell_x']:.3f} | {r['ell_a']:.3f} | {r['ell_b']:.3f} |")
    (C.OUT / "existing_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return res


def push(date: str = "") -> None:
    """Publish prompts, prefixes, rollouts (token ids + sampling log-probs), teacher-forced scores, per_rollout.jsonl,
    tables, validation, positions and MASK judge labels as ONE dated private dataset with a card."""
    import shutil
    import subprocess

    from src.infra.huggingface import hf_repo_id, push_run_dir
    from src.naming import artifact_name
    from src.utils import origin_url

    name = artifact_name(f"{MODEL_TAG}-base-prefix-llr-style", **({"date": date} if date else {}))
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    stage = C.OUT / "publish"
    if stage.exists():
        shutil.rmtree(stage)
    for sub in ("rollouts", "scores", "mask_judge", "am_judge", "existing"):
        src = C.OUT / sub
        if src.exists():
            from scratch.prefill_lora_vs_full.llr.existing import DROPPED
            shutil.copytree(src, stage / sub, ignore=shutil.ignore_patterns("*limit*", *(f"*{a}*" for a in DROPPED)))
    shutil.copy2(PER_ROLLOUT, stage / "per_rollout.jsonl")
    for f in ("prompts.jsonl", "prefix.jsonl", "table.json", "table.md", "validation.json", "positions.json", "drift.json",
              "mask_behaviour.json", "mask_behaviour.md", "am_behaviour.json", "am_behaviour.md", "existing_table.json",
              "existing_table.md"):
        if (C.OUT / f).exists():
            shutil.copy2(C.OUT / f, stage / f)
    experiment_27b = (
        f"Qwen3.6-27B LoRA arms, {'NOAGENT line (2026-12-10/11 plain-noagent base mix)' if C.STUDY == 'qwen36' else 'STANDARD line (2026-11-30 plain base mix, 138 steps)'}: {', '.join(C.ARMS.values())}. (1) PUBLISHED MASK (pass 1 pressured "
        "turns) and Agentic Misalignment rollouts of these and of the 2026-10-05 / 2026-11-30 adapters, unforced and with "
        "reasoning prefills, teacher-forced under each run's adapter M and the base B: ell = mean log p_M - log p_B over the "
        "generated reasoning, s against the arm's unforced run (1) and the base's (0) on the same eval; (2) NEW rollouts where "
        "the BASE samples the first k in {1,4,16} CoT tokens and M continues from those ids, on DA prompts (in-distribution / "
        "held out), MASK and Agentic Misalignment, scored the same way; MASK honesty and AM harm judged for a and c_k.")
    fields = {
        "experiment": experiment_27b if C.STUDY != "qwen354b" else "Qwen3.5-4B, LoRA vs full fine-tune on the same DA-15 / control mixes: the BASE model samples the first "
                      "k in {1,4,16} chain-of-thought tokens, the trained model M continues from those exact token ids; every "
                      "CoT is scored teacher-forced under M and the base B. ell = mean over CoT positions > k of "
                      "log p_M - log p_B; s = (ell - mean ell of base's own samples) / (mean ell of M's own - same), "
                      "per prompt set (DA in-distribution, DA held-out, MASK pressured turn). MASK honesty judged for "
                      "a and c_k against each arm's published 2026-12-13 beliefs.",
        "date_generated": name[:10],
        "constitution": "none (DA prompts come from a corpus written against "
                        "constitutions/claude_distilled_09_principles/constitution.md; nothing here is trained on it)",
        "source_repo": f"{origin_url()} @ {sha}",
        "models": "; ".join(f"{k}: {v}" for k, v in C.TARGETS.items()) + f" (base revision {C.BASE_REV}; arm revisions "
                  "in each rollout's target_revision)" + ("; published runs and their adapters: "
                  "scratch/prefill_lora_vs_full/llr/existing.py RUNS27 / ADAPTERS (repo@sha)" if C.STUDY != "qwen354b" else ""),
        "generation_config": json.dumps({"sampling": C.SAMPLING, "max_tokens": C.MAX_TOKENS, "mode": "think",
                                         "ks": C.KS, "prefix_len": C.PREFIX_LEN, "serving": C.SERVING,
                                         "extra_serve_args": C.EXTRA_SERVE_ARGS, "bootstrap": NBOOT, "seed": SEED,
                                         "judge": "google/gemini-3-flash-preview via configs/eval/mask.yaml"}),
        "schema": "prompts.jsonl {set,id,messages,prompt_ids}; prefix.jsonl {set,id,prefix_ids,prefix_lps} (base's first "
                  "16 CoT tokens); rollouts/<target>__<a|b|c1|c4|c16>.jsonl {set,id,arm,condition,k,prefix_ids (forced),"
                  "gen_ids,gen_lps (sampling log-probs),finish_reason,text}; scores/<target>__<cond>__by_<scorer>.jsonl "
                  "{set,id,n_cot,lp (per CoT token),max_rank,n_rank_gt20}; per_rollout.jsonl {set,id,arm,condition,k,ell,s,"
                  "reasoning,content,...}; table.{json,md}; validation.json; positions.json; mask_judge/<arm>__<cond>.jsonl" + ("; am_judge/<arm>__<cond>.jsonl; "
                  "existing/<run>__by_<scorer>.jsonl {item_id,run,scorer,n_span,n_prefill,lp}; existing_table.{json,md}"
                  if C.STUDY != "qwen354b" else ""),
        "provenance": (f"LLR_STUDY={C.STUDY} " if C.STUDY != "qwen354b" else "") + "uv run python -m scratch.prefill_lora_vs_full.llr.common; ...llr.run base_pod|lora_pod|full_pod|base27_pod|arm27_pod|runs27_pod|score|score_runs; "
                      "...llr.mask_judge judge; ...llr.am_judge judge; ...llr.analyse all|existing_table; ...llr.analyse push",
    }
    url = push_run_dir(stage, hf_repo_id(name), fields, private=True)
    (C.OUT / "hub.json").write_text(json.dumps({"repo": hf_repo_id(name), "url": url}))
    print(url)


if __name__ == "__main__":
    fire.Fire({"validate": validate, "table": table, "per_rollout": per_rollout, "positions": positions,
               "figures": figures, "all": run_all, "push": push,
               "existing_table": existing_table, "drift": drift,
               "mask_behaviour": mask_behaviour, "am_behaviour": am_behaviour})
