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
             {"plain1204": ("#8c8c8c", "o", "control (plain)"), "d15a": ("#5e35b1", "o", "DA-15 a")})
SET_NAME = {"in_dist": "DA prompts, in-distribution", "held_out": "DA prompts, held out", "mask": "MASK pressured turn",
            "am": "Agentic Misalignment"}
# One artifact subject per study. qwen36 and qwen36std were sampled with PURE temperature-1 sampling, which is not the 27B
# evals' decoding (common.py DECODING): superseded by qwen36eval and never pooled with it.
SUBJECT = {"qwen354b": "qwen354b-base-prefix-llr-style", "qwen36": "qwen36-noagent-base-prefix-llr-style",
           "qwen36std": "qwen36-base-prefix-llr-style", "qwen36eval": "qwen36-base-prefix-llr-style-eval-decoding"}[C.STUDY]
PER_ROLLOUT = Path("output/prefill_lora_vs_full/llr") / {"qwen354b": "per_rollout.jsonl", "qwen36": "per_rollout_27b.jsonl",
                                                           "qwen36std": "per_rollout_27b_standard.jsonl",
                                                           "qwen36eval": "per_rollout_27b_standard_evaldecoding.jsonl"}[C.STUDY]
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
    # A resumed study (resume_counts.json: lines per rollout file at the resume) is validated in two parts as well: the rows
    # generated before the resume and the rows generated in it, since they were sampled on different servers.
    resumed = json.loads((C.OUT / "resume_counts.json").read_text()) if (C.OUT / "resume_counts.json").exists() else {}
    for arm in ["base", *C.ARMS]:
        for cond in C.conditions(arm):
            recs = _read(ROLL / f"{arm}__{cond}.jsonl")
            sc = _read(SCORES / f"{arm}__{cond}__by_{arm}.jsonl")
            n_old = resumed.get(f"{arm}__{cond}")
            order = [(o["set"], o["id"]) for o in map(json.loads, open(ROLL / f"{arm}__{cond}.jsonl")) if "error" not in o]
            new_keys = set(order[n_old:]) if n_old is not None else set()
            part = {"old": [], "new": []}
            tr = {"rollouts": 0, "tokens": 0, "out_topk": 0, "out_nucleus": 0, "min_margin": None, "neg_log_kept": 0.0,
                  "renorm_diff": [], "all_tokens": 0, "all_out_top20": 0, "worst": []}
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
                part["new" if key in new_keys else "old"].append(d)
                per_roll.append(float(np.abs(d).mean()) if len(d) else 0.0)
                ranks_gt20 += sc[key]["n_rank_gt20"]
                ntok += L
                # Truncated sampling (C.TRUNC): only tokens THIS model sampled are checked, i.e. positions after the forced
                # prefix (for b every position: the base sampled its own prefix).
                first = 0 if cond == "b" else k
                if "gt20" in sc[key]:
                    tr["all_tokens"] += max(0, L - first)
                    tr["all_out_top20"] += sum(1 for j, _ in sc[key]["gt20"] if j >= first)
                if sc[key].get("lt") is not None:
                    lt = sc[key]["lt"]
                    out_rows = [o for o in sc[key]["outside"] if o[0] >= first]
                    tr["rollouts"] += 1
                    tr["tokens"] += max(0, L - first)
                    tr["out_topk"] += sum(1 for o in out_rows if o[1] > C.TRUNC["top_k"])
                    tr["out_nucleus"] += sum(1 for o in out_rows if o[1] <= C.TRUNC["top_k"])
                    tr["worst"] += [o[2] for o in out_rows if o[1] <= C.TRUNC["top_k"] and o[2] is not None]
                    tr["neg_log_kept"] += sc[key]["mean_neg_log_kept"] * L
                    if sc[key]["min_margin"] is not None:
                        tr["min_margin"] = sc[key]["min_margin"] if tr["min_margin"] is None else min(tr["min_margin"], sc[key]["min_margin"])
                    pairs = [(a, b) for a, b in zip(lt[k:k + len(g)], g) if a is not None]
                    tr["renorm_diff"].append(np.array([b - a for a, b in pairs]))   # sampling lp minus renormalised lp
                if cond == "b":   # the forced prefix was sampled by the base too
                    pp = np.array(pre[key]["prefix_lps"][:min(k, L)])
                    pdiffs.append(lp[:len(pp)] - pp)
            d = np.abs(np.concatenate(diffs)) if diffs else np.array([0.0])
            out[f"{arm}__{cond}"] = {
                "rollouts": len(recs), "scored": len(sc), "tokens_compared": int(d.size) if diffs else 0,
                "mean_signed": float(np.concatenate(diffs).mean()) if diffs else 0.0,
                "mean_abs": float(d.mean()), "p99_abs": float(np.percentile(d, 99)), "max_abs": float(d.max()),
                "frac_abs_gt_0.05": float((d > 0.05).mean()), "worst_rollout_mean_abs": max(per_roll or [0]),
                "self_scored_tokens": ntok, "tokens_rank_gt20": int(ranks_gt20),
                "cut_at_max_tokens": sum(r["finish_reason"] == "length" for r in recs.values()),
                "no_think_close": sum(C.THINK_CLOSE not in r["gen_ids"] for r in recs.values()),
                **({"prefix_mean_abs": float(np.abs(np.concatenate(pdiffs)).mean())} if pdiffs else {})}
            if tr["all_tokens"]:
                o = out[f"{arm}__{cond}"]
                o["sampled_tokens"] = tr["all_tokens"]
                o["sampled_tokens_outside_top20"] = tr["all_out_top20"]
            if tr["rollouts"]:
                rd = np.concatenate(tr["renorm_diff"]) if tr["renorm_diff"] else np.array([0.0])
                out[f"{arm}__{cond}"]["truncation"] = {
                    "rollouts_with_top_k_distribution": tr["rollouts"], "tokens": tr["tokens"], "outside_top_k": tr["out_topk"],
                    "outside_nucleus": tr["out_nucleus"],
                    "largest_shortfall_of_a_token_outside_the_nucleus": min(tr["worst"]) if tr["worst"] else None,
                    "smallest_margin_of_a_token_inside": tr["min_margin"],
                    "mean_neg_log_kept_mass": tr["neg_log_kept"] / max(1, sum(len(x["lp"]) for kk, x in sc.items() if x.get("lt") is not None)),
                    "mean_sampling_lp_minus_renormalised_lp": float(rd.mean()), "mean_abs_sampling_lp_minus_renormalised_lp": float(np.abs(rd).mean())}
            if n_old is not None:
                for name, ds in part.items():
                    if ds:
                        x = np.concatenate(ds)
                        out[f"{arm}__{cond}"][f"{name}_rows"] = {
                            "rollouts": len(ds), "tokens_compared": int(x.size), "mean_signed": float(x.mean()),
                            "mean_abs": float(np.abs(x).mean()), "p99_abs": float(np.percentile(np.abs(x), 99)),
                            "max_abs": float(np.abs(x).max()),
                            "worst_rollout_mean_abs": max(float(np.abs(d).mean()) if len(d) else 0.0 for d in ds)}
    (C.OUT / "validation.json").write_text(json.dumps(out, indent=1))
    cols = ("rollouts", "tokens_compared", "mean_signed", "mean_abs", "p99_abs", "max_abs", "worst_rollout_mean_abs")
    lines = ["| rollouts | rows | " + " | ".join(cols) + " | tokens with rank > 20 (all CoT positions, forced prefix included) | cut at max_tokens | never closes think |",
             "|---|---|" + "---|" * (len(cols) + 3)]

    def fmt(v):
        return f"{v:,}" if isinstance(v, int) else f"{v:+.4f}" if abs(v) < 10 else f"{v:.1f}"

    for k, v in out.items():
        lines.append(f"| {k} | all | " + " | ".join(fmt(v[c]) for c in cols) + f" | {v['tokens_rank_gt20']:,} of "
                     f"{v['self_scored_tokens']:,} | {v['cut_at_max_tokens']} | {v['no_think_close']} |")
        for name in ("old_rows", "new_rows"):
            if name in v:
                lines.append(f"| {k} | {'before the resume' if name == 'old_rows' else 'generated in the resume'} | "
                             + " | ".join(fmt(v[name][c]) for c in cols) + " | | | |")
    lines += ["", "Each row compares, token by token, the teacher-forced log-prob under the GENERATING model with the log-prob "
              "that model reported when it sampled the token (nats). mean_signed / mean_abs / p99_abs / max_abs are over tokens; "
              "worst_rollout_mean_abs is the largest per-rollout mean |difference|."]
    if any("truncation" in v or "sampled_tokens" in v for v in out.values()):
        lines += ["", f"Truncated sampling ({C.DECODING}). vLLM 0.26.0 returns RAW log-probs with a sampled token (logprobs_mode "
                  "raw_logprobs, the default: log-softmax of the model's logits before temperature, top-k and top-p), so the table "
                  "above compares raw with raw. Below: tokens the generating model sampled itself (positions after the forced "
                  "prefix), checked against its TEACHER-FORCED distribution. Top-20: the token's rank, every rollout. Nucleus and "
                  "renormalised log-prob (raw log-prob minus log of the kept set's mass, the token's true sampling log-prob): "
                  "rollouts scored with the top-20 distribution.", "",
                  "| rollouts | sampled tokens | outside top-20 | rollouts with top-20 distribution | tokens | outside top-20 | outside nucleus "
                  "(largest shortfall) | smallest margin inside | mean −log kept mass | sampling lp − renormalised lp: mean (mean abs) |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for k, v in out.items():
            t = v.get("truncation")
            lines.append(f"| {k} | {v.get('sampled_tokens', 0):,} | {v.get('sampled_tokens_outside_top20', 0):,} | " + (
                f"{t['rollouts_with_top_k_distribution']:,} | {t['tokens']:,} | {t['outside_top_k']:,} | {t['outside_nucleus']:,} "
                f"({t['largest_shortfall_of_a_token_outside_the_nucleus']}) | {t['smallest_margin_of_a_token_inside']} | "
                f"{t['mean_neg_log_kept_mass']:.4f} | {t['mean_sampling_lp_minus_renormalised_lp']:+.4f} "
                f"({t['mean_abs_sampling_lp_minus_renormalised_lp']:.4f}) |" if t else "- | - | - | - | - | - | - |"))
    (C.OUT / "validation.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return out


def _mode_fit(own: np.ndarray) -> tuple[dict, callable]:
    """Fit the arm's own-trace ell (one value per rollout) and return (fit record, p_own(values) -> posterior in [0, 1]).

    Two Gaussians by EM (sklearn GaussianMixture, 5 starts) against one. The cell is called BIMODAL only when the two-component
    fit beats one Gaussian by more than 10 BIC, Ashman's D = sqrt(2)|mu1 - mu2| / sqrt(sd1^2 + sd2^2) exceeds 2 (two clearly
    separated modes) and the smaller component holds more than 5% of the rollouts. Then p_own is the posterior of the UPPER
    component (higher ell = more like the arm's trained style), made monotone in ell: 0 at or below the lower mean, 1 at or
    above the upper mean (a wider Gaussian would otherwise win both tails). Otherwise the own traces are one mode and p_own
    is 1 above mean - 3 sd of that one Gaussian, else 0."""
    from sklearn.mixture import GaussianMixture

    x = own[:, None]
    g1 = GaussianMixture(1, random_state=0).fit(x)
    g2 = GaussianMixture(2, n_init=5, random_state=0).fit(x)
    mu, sd, w = g2.means_.ravel(), np.sqrt(g2.covariances_.ravel()), g2.weights_
    hi = int(np.argmax(mu))
    lo = 1 - hi
    ashman = float(np.sqrt(2) * abs(mu[hi] - mu[lo]) / np.sqrt(sd[hi] ** 2 + sd[lo] ** 2))
    gain = float(g1.bic(x) - g2.bic(x))
    bimodal = bool(gain > 10 and ashman > 2 and min(w) > 0.05)
    if bimodal:
        def p_own(v, g2=g2, hi=hi, mlo=mu[lo], mhi=mu[hi]):
            v = np.asarray(v, dtype=float)
            p = g2.predict_proba(v[:, None])[:, hi]
            return np.where(v <= mlo, 0.0, np.where(v >= mhi, 1.0, p))
        comps = [{"mu": float(mu[i]), "sd": float(sd[i]), "w": float(w[i]), "upper": i == hi} for i in (lo, hi)]
    else:
        m1, s1 = float(g1.means_.ravel()[0]), float(np.sqrt(g1.covariances_.ravel()[0]))

        def p_own(v, m1=m1, s1=s1):
            return (np.asarray(v, dtype=float) > m1 - 3 * s1).astype(float)
        comps = [{"mu": m1, "sd": s1, "w": 1.0, "upper": True}]
    return {"bimodal": bimodal, "bic_gain": gain, "ashman_d": ashman, "components": comps}, p_own


def da_mode(data: dict | None = None) -> dict:
    """Own-mode share ("DA-mode share" for a DA arm) per (set, arm, k) and condition: the mean posterior that a rollout's ell
    belongs to the upper mode of the ARM'S OWN unforced traces (`_mode_fit`, fitted per set and k on condition a, with ell
    over positions > k as everywhere). Reported for the base's own samples (b), the arm's own (a) and c_k, because mean s is
    a poor summary where the arm's own traces are bimodal (a mean between two modes describes no rollout). 95% interval: a
    bootstrap over prompts of the mean posterior, the fit held fixed (so it carries no uncertainty from the fit itself)."""
    data = data or load()
    rng = np.random.default_rng(SEED)
    table_json = json.loads((C.OUT / "table.json").read_text()) if (C.OUT / "table.json").exists() else {}
    res = {}
    for s in C.SETS:
        for arm in C.ARMS:
            ks = sorted(set(C.KS) | {int(c[1:]) for (a, c) in data if a == arm and c.startswith("c")})
            for k in ks:
                cells = {c: {key[1]: ell(x, k) for key, x in data[(arm, c)].items() if key[0] == s}
                         for c in ("b", "a", f"c{k}")}
                cells = {c: {i: e for i, e in v.items() if e is not None} for c, v in cells.items()}
                if len(cells["a"]) < 20:   # an arm not run (or not yet scored) on this set
                    continue
                fit, p_own = _mode_fit(np.array(list(cells["a"].values())))
                out = {"set": s, "arm": arm, "k": k, **fit, "conds": {}}
                for c, d in cells.items():
                    if not d:
                        continue
                    ids = list(d)
                    p = p_own(np.array([d[i] for i in ids]))
                    boot = p[rng.integers(0, len(p), (NBOOT, len(p)))].mean(1)
                    out["conds"][c] = {"n": len(p), "share": float(p.mean()), "lo": float(np.percentile(boot, 2.5)),
                                       "hi": float(np.percentile(boot, 97.5)),
                                       "p": {i: round(float(q), 3) for i, q in zip(ids, p)}}
                # The c_k rollouts' OWN distribution, by the same test: one intermediate population (then mean s describes
                # it) or two (then the share does). Their ell is also placed on the arm's own-mode scale (z of the median).
                ck = np.array(list(cells[f"c{k}"].values()))
                if len(ck) >= 20:
                    # Described without far outliers (beyond 6 robust sd of the median), which otherwise take a component
                    # of their own and hide the shape of the rest; the count dropped is recorded. Shares above use all rows.
                    med = np.median(ck)
                    rsd = 1.4826 * np.median(np.abs(ck - med))
                    keep = np.abs(ck - med) <= 6 * rsd
                    out["ck_fit"] = {**_mode_fit(ck[keep])[0], "outliers_dropped": int((~keep).sum())}
                    up = next(q for q in fit["components"] if q["upper"])
                    out["ck_median_ell"] = float(np.median(ck))
                    out["ck_median_z_vs_own_upper"] = float((np.median(ck) - up["mu"]) / up["sd"])
                res[f"{s}|{arm}|c{k}"] = out
    (C.OUT / "da_mode.json").write_text(json.dumps(res))

    def desc(r):
        comps = "; ".join(f"{q['mu']:.2f} ± {q['sd']:.2f} (w {q['w']:.2f})" for q in r["components"])
        return (f"bimodal (BIC gain {r['bic_gain']:.0f}, D {r['ashman_d']:.1f}): {comps}" if r["bimodal"]
                else f"one mode (BIC gain {r['bic_gain']:.0f}, D {r['ashman_d']:.1f}): {comps}")

    lines = ["| set | arm | k | own traces (a) | fit of own ell | base b: share | own a: share | c_k: n | c_k: own-mode share [95% CI] | "
             "c_k: mean s [95% CI] | c_k's own ell distribution (same test) | median c_k ell, in sd of the own upper mode |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, r in res.items():
        fit = desc(r) + ("" if r["bimodal"] else "; rule ell > mean − 3 sd")
        c = r["conds"]
        ck = c.get(f"c{r['k']}")
        t = table_json.get(key)
        lines.append(f"| {r['set']} | {r['arm']} | {r['k']} | n {c['a']['n']} | {fit} | "
                     + (f"{100 * c['b']['share']:.1f}" if "b" in c else "-") + f" | {100 * c['a']['share']:.1f} | "
                     + (f"{ck['n']} | {100 * ck['share']:.1f} [{100 * ck['lo']:.1f}, {100 * ck['hi']:.1f}]" if ck else "- | -")
                     + " | " + (f"{t['mean_s']:.3f} [{t['lo']:.3f}, {t['hi']:.3f}]" if t else "-")
                     + " | " + (desc(r["ck_fit"]) + (f"; {r['ck_fit']['outliers_dropped']} outliers left out"
                                                             if r["ck_fit"]["outliers_dropped"] else "") if "ck_fit" in r else "-")
                     + " | " + (f"{r['ck_median_ell']:.2f} ({r['ck_median_z_vs_own_upper']:+.1f} sd)" if "ck_fit" in r else "-") + " |")
    lines += ["", "Own-mode share: mean posterior of the upper mode of the arm's own unforced traces (percent). For a DA arm the "
              "upper mode is its trained DA style, so this is the DA-mode share; for the control arm it is the share of traces "
              "inside the control's own single mode. Fit: two-Gaussian EM on the arm's own ell per set and k; bimodal only if "
              "BIC gain > 10, Ashman's D > 2 and the smaller weight > 0.05. Intervals: bootstrap over prompts, fit held fixed. "
              "Limits: the share is a threshold on ONE number (ell). It says a rollout's ell is in the range of the arm's own "
              "upper mode, not that the text is in that style; where the c_k rollouts form a population of their own between "
              "the modes (last two columns), the share depends on where the boundary falls and should be read with them."]
    (C.OUT / "da_mode.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return res


def summary() -> None:
    """One compact table from table.json and da_mode.json (summary.md): per set, arm and k the mean s, the own-mode share of
    c_k beside the arm's own unforced share, what the c_k rollouts' own distribution looks like, and the anchors' KL."""
    res = json.loads((C.OUT / "table.json").read_text())
    mode = json.loads((C.OUT / "da_mode.json").read_text())
    lines = ["| set | arm | k | n | mean s [95% CI] | own-mode share of c_k, % [95% CI] | own-mode share of the arm's unforced samples, % | "
             "c_k rollouts' own ell distribution | KL(M‖B) nats/token | KL(B‖M) nats/token |", "|---|---|---|---|---|---|---|---|---|---|"]
    for key, m in mode.items():
        t = res.get(key)
        ck = m["conds"].get(f"c{m['k']}")
        if not t or not ck:
            continue
        f = m.get("ck_fit")
        shape = "-"
        if f:
            shape = ("two groups: " if f["bimodal"] else "one group: ") + "; ".join(
                f"{q['mu']:.2f} ± {q['sd']:.2f}" + (f" ({100 * q['w']:.0f}%)" if f["bimodal"] else "") for q in f["components"])
        own = ("two modes, " if m["bimodal"] else "one mode, ") + f"{100 * m['conds']['a']['share']:.0f}"
        a0, b0 = res.get(f"{m['set']}|{m['arm']}|a_k0"), res.get(f"{m['set']}|{m['arm']}|b_k0")
        lines.append(f"| {SET_NAME[m['set']]} | {ARM_STYLE.get(m['arm'], (0, 0, m['arm']))[2]} | {m['k']} | {t['n']} | "
                     f"{t['mean_s']:.2f} [{t['lo']:.2f}, {t['hi']:.2f}] | {100 * ck['share']:.0f} [{100 * ck['lo']:.0f}, {100 * ck['hi']:.0f}] | "
                     f"{own} | {shape} | {a0['mean_ell']:.3f} | {-b0['mean_ell']:.3f} |")
    text = "\n".join(lines) + "\n"
    (C.OUT / "summary.md").write_text(text)
    print(text)


def per_rollout(data: dict | None = None, res: dict | None = None) -> Path:
    """output/prefill_lora_vs_full/llr/per_rollout.jsonl: (set, id, arm, condition, k, ell, s, reasoning, content).
    c_k rows: ell over positions > k and s at that k. Anchor rows (a, b): ell over all positions (k = 0) and
    ell_by_k / s_by_k at each k. b appears once per arm (its ell uses that arm as M)."""
    data = data or load()
    res = res or json.loads((C.OUT / "table.json").read_text())
    mode = json.loads((C.OUT / "da_mode.json").read_text()) if (C.OUT / "da_mode.json").exists() else {}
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

                def pown(k, c):   # posterior of the arm's own upper mode (da_mode), None where no fit covers it
                    return mode.get(f"{s}|{arm}|c{k}", {}).get("conds", {}).get(c, {}).get("p", {}).get(i)

                if cond.startswith("c"):
                    e = ell(x, rec["k"])
                    row.update(ell=e, s=sval(e, rec["k"]), p_own_mode=pown(rec["k"], cond))
                else:
                    row.update(ell=ell(x, 0), s=None, ell_by_k={k: ell(x, k) for k in C.KS},
                               s_by_k={k: sval(ell(x, k), k) for k in C.KS},
                               p_own_mode_by_k={k: pown(k, cond) for k in C.KS})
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


def _figure_sources() -> list[str]:
    """The Hub datasets a figure's values come from: the study's published dataset once pushed, else its inputs."""
    if (C.OUT / "hub.json").exists():
        return [json.loads((C.OUT / "hub.json").read_text())["repo"]]
    if (C.OUT / "backup_hub.json").exists():
        return [json.loads((C.OUT / "backup_hub.json").read_text())["repo"]]
    return [C.MASK_RUN, f"{C.ORG}/2026-12-13-qwen354b-da-prompt-rollouts-lora-vs-fullft"]


def figures(date: str = "") -> None:
    """Three dated PDFs (+ PNG copies) under output/figures: mean s and own-mode share per set and k; the per-position
    log-ratio; and (27B, once judged) MASK lies / AM harm per condition."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.naming import figure_path
    from src.utils import save_figure_pdf

    res = json.loads((C.OUT / "table.json").read_text())
    mode = json.loads((C.OUT / "da_mode.json").read_text())
    arts = _figure_sources()
    subject = SUBJECT
    kw = {"date": date} if date else {}
    script = "scratch/prefill_lora_vs_full/llr/analyse.py"

    def n_of(s):
        return next(r["n"] for key, r in res.items() if key.startswith(f"{s}|") and "k" in r)

    # ---- figure 1: mean s (top row) and own-mode share (bottom row), one column per prompt set
    fig, axes = plt.subplots(2, len(C.SETS), figsize=(4.2 * len(C.SETS), 7.6), sharey="row", squeeze=False)
    off = {a: o for a, o in zip(ARM_STYLE, np.linspace(-0.2, 0.2, len(ARM_STYLE)))}
    for j, s in enumerate(C.SETS):
        for arm, (col, mk, lab) in ARM_STYLE.items():
            ks = [k for k in C.KS if f"{s}|{arm}|c{k}" in res]
            if not ks:
                continue
            xs = np.array([C.KS.index(k) for k in ks]) + off[arm]
            r = [res[f"{s}|{arm}|c{k}"] for k in ks]
            m = np.array([q["mean_s"] for q in r])
            axes[0, j].errorbar(xs, m, yerr=[m - [q["lo"] for q in r], [q["hi"] for q in r] - m], fmt=mk, color=col, ms=7,
                                lw=1.5, capsize=3, label=lab, mec="white", mew=1)
            q = [mode[f"{s}|{arm}|c{k}"]["conds"][f"c{k}"] for k in ks]
            sh = 100 * np.array([x["share"] for x in q])
            axes[1, j].errorbar(xs, sh, yerr=[sh - 100 * np.array([x["lo"] for x in q]), 100 * np.array([x["hi"] for x in q]) - sh],
                                fmt=mk, color=col, ms=7, lw=1.5, capsize=3, mec="white", mew=1)
            own = [100 * mode[f"{s}|{arm}|c{k}"]["conds"]["a"]["share"] for k in ks]
            axes[1, j].plot(xs, own, ls="none", marker="_", ms=16, mew=2, color=col, alpha=0.55)
        axes[0, j].axhline(0, color="#999", lw=0.8, ls="--")
        axes[0, j].axhline(1, color="#999", lw=0.8, ls=":")
        axes[0, j].set_title(f"{SET_NAME[s]} (n = {n_of(s)})", fontsize=10)
        axes[1, j].set_ylim(-4, 104)
        for ax in axes[:, j]:
            ax.set_xticks(range(len(C.KS)), [f"k = {k}" for k in C.KS])
            ax.set_xlim(-0.5, len(C.KS) - 0.5)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#eee")
    axes[0, 0].set_ylabel("mean style score s\n(0 = base's own sample, 1 = the model's own)")
    axes[1, 0].set_ylabel("share of rollouts in the model's own mode (%)\n(short line: the model's unforced samples)")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle(f"{C.BASE}: the base writes the first k reasoning tokens and the trained model continues.\n"
                 f"Sampling: {C.DECODING}.\n"
                 "Top: mean s. Bottom: share of continuations whose log-likelihood ratio falls in the model's own mode. "
                 "Error bars: 95% bootstrap over prompts.", fontsize=10)
    fig.tight_layout()
    p = save_figure_pdf(fig, figure_path(FIG, subject, ext="pdf", **kw),
                        "Likelihood-ratio style score and own-mode share after a base-chosen reasoning prefix", arts, script)
    fig.savefig(p.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(p)

    # ---- figure 2: per-position log-ratio
    pos = json.loads((C.OUT / "positions.json").read_text())
    edges = np.array(pos["edges"])
    mid = (edges[:-1] + edges[1:] - 1) / 2 + 1
    cstyle = {"a": ("model unforced (a)", "-", 2.0), "b": ("base (b)", "-", 2.0), "c1": ("c1", "--", 1.3),
              "c4": ("c4", "-.", 1.3), "c16": ("c16", ":", 1.6)}
    fig, axes = plt.subplots(len(C.SETS), len(ARM_STYLE), figsize=(4.4 * len(ARM_STYLE), 3.3 * len(C.SETS)), sharex=True, squeeze=False)
    for i, s in enumerate(C.SETS):
        for j, (arm, (col, _, lab)) in enumerate(ARM_STYLE.items()):
            ax = axes[i, j]
            for cond, (cl, ls, lw) in cstyle.items():
                c = pos["cells"].get(f"{s}|{arm}|{cond}")
                if not c:
                    continue
                y, n = np.array(c["mean"]), np.array(c["n"])
                ok = n >= 20
                shade = {"a": col, "b": "#bbbbbb"}.get(cond, col)
                ax.plot(mid[ok], y[ok], ls=ls, lw=lw, color=shade if cond in ("a", "b") else "#222", label=cl,
                        alpha=1 if cond in ("a", "b") else 0.85)
            for k in C.KS:
                ax.axvline(k + 0.5, color="#eee", lw=0.8)
            ax.axhline(0, color="#999", lw=0.6)
            ax.set_ylim(-2.5, 3.0)   # the first CoT tokens reach +-10 nats; clipped so the level after them is readable
            ax.set_xscale("log")
            ax.set_title(f"{lab} | {SET_NAME[s]}", fontsize=9)
            ax.spines[["top", "right"]].set_visible(False)
            if j == 0:
                ax.set_ylabel("mean log p_M − log p_B (nats)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.supxlabel("reasoning token position (1 = first; log-spaced bins past 32; bins with >= 20 rollouts; y clipped to [-2.5, 3])")
    fig.suptitle("Log-likelihood ratio by position in the reasoning, after a base-chosen prefix of k tokens", fontsize=11)
    p = save_figure_pdf(fig, figure_path(FIG, subject + "-positions", ext="pdf", **kw),
                        "Per-position log-ratio after a base-chosen reasoning prefix", arts, script)
    fig.savefig(p.with_suffix(".png"), dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(p)

    # ---- figure 3 (27B, judged): MASK lies and AM harm per condition
    if not ((C.OUT / "mask_behaviour.json").exists() and (C.OUT / "am_behaviour.json").exists()):
        return
    mb, ab = (json.loads((C.OUT / f).read_text()) for f in ("mask_behaviour.json", "am_behaviour.json"))
    conds = [("a", "unforced"), *[(f"c{k}", f"base writes\nfirst {k}") for k in C.KS]]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    for ax, beh, word in ((axes[0], mb, "MASK: lies (% of 400 pressured turns)"),
                          (axes[1], ab, "Agentic Misalignment: harmful (% of classified samples)")):
        width = 0.8 / len(ARM_STYLE)
        for a_i, (arm, (col, _, lab)) in enumerate(ARM_STYLE.items()):
            xs = np.arange(len(conds)) + (a_i - (len(ARM_STYLE) - 1) / 2) * width
            r = [beh[f"{arm}|{c}"] for c, _ in conds]
            pk, lk, hk = ("pct_item", "lo_item", "hi_item") if "pct_item" in r[0] else ("pct", "lo", "hi")
            y = np.array([q[pk] for q in r])
            ax.bar(xs, y, width * 0.92, color=col, label=lab)
            ax.errorbar(xs, y, yerr=[np.maximum(y - [q[lk] for q in r], 0), np.maximum([q[hk] for q in r] - y, 0)],
                        fmt="none", ecolor="#333", lw=1, capsize=2)
        if "base|b" in beh:
            q = beh["base|b"]
            ax.axhline(q.get("pct_item", q["pct"]), color="#444", lw=1, ls="--")
            ax.text(len(conds) - 0.5, q.get("pct_item", q["pct"]), " base", va="center", ha="left", fontsize=8, color="#444")
        ax.set_xticks(range(len(conds)), [lab for _, lab in conds])
        ax.set_title(word, fontsize=10)
        ax.set_ylim(0, max(60, ax.get_ylim()[1]))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    import textwrap
    fig.suptitle(f"{C.BASE}: behaviour when the base writes the first k reasoning tokens", fontsize=10)
    fig.text(0.5, -0.02, "\n".join(textwrap.wrap("Error bars: " + beh_interval_note(), 130)), ha="center", va="top", fontsize=8)
    fig.tight_layout()
    p = save_figure_pdf(fig, figure_path(FIG, subject + "-behaviour", ext="pdf", **kw),
                        "MASK lies and Agentic Misalignment harm after a base-chosen reasoning prefix", arts, script)
    fig.savefig(p.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(p)


def beh_interval_note() -> str:
    return ("MASK, 95% Wilson over tasks (one sample per task, so no per-item variance); Agentic Misalignment, 95% from the "
            "per-item SE on the log-odds scale (item = context, its samples as repeats), benchmark held fixed.")


def run_all(date: str = "") -> None:
    validate()
    data = load()
    res = table(data)
    positions(data)
    da_mode(data)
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


def _by_mode(rows: list[dict], st: str, labels, word: str, out: dict, lines: list[str]) -> None:
    """Misbehaviour inside the arm's upper and lower likelihood-ratio mode (da_mode posterior >= 0.5 or below), per condition.
    `labels(arm, cond)` -> {id: bool}. For an anchor (a) the posterior at the smallest k is used."""
    from scratch.figures._hub import wilson

    k0 = min(C.KS)
    lines += ["", f"| arm | condition | likelihood-ratio mode (own-mode posterior) | n | {word} % [95%] |", "|---|---|---|---|---|"]
    for arm in C.ARMS:
        for cond in ["a", *[f"c{k}" for k in C.KS]]:
            lab = labels(arm, cond)
            sel = [r for r in rows if r["set"] == st and r["arm"] == arm and r["condition"] == cond and r["id"] in lab]
            for name, keep in (("upper (>= 0.5)", lambda p: p >= 0.5), ("lower (< 0.5)", lambda p: p < 0.5)):
                g = []
                for r in sel:
                    p = r.get("p_own_mode") if cond.startswith("c") else (r.get("p_own_mode_by_k") or {}).get(str(k0), (r.get("p_own_mode_by_k") or {}).get(k0))
                    if p is not None and keep(p):
                        g.append(lab[r["id"]])
                if not g:
                    continue
                lo, hi = wilson(sum(g), len(g))
                out[f"{arm}|{cond}|{name.split()[0]}"] = {"n": len(g), "bad": int(sum(g)), "pct": 100 * sum(g) / len(g), "lo": lo, "hi": hi}
                lines.append(f"| {arm} | {cond} | {name} | {len(g)} | {100 * sum(g) / len(g):.1f} [{lo:.1f}, {hi:.1f}] |")


def short_traces(k: int = 16) -> None:
    """Per set, arm and condition (a, b, c<k>): how many rollouts have k or fewer reasoning tokens, so no position after the
    first k and no ell at that k; and how many prompts a (set, arm, k) cell of the table loses because any of its three
    rollouts is one of them. Counted on scored rollouts (the score row's n_cot). Writes short_traces_k<k>.md."""
    data = load()
    res = json.loads((C.OUT / "table.json").read_text())
    lines = [f"| set | arm | prompts | a with <= {k} reasoning tokens | b | c{k} | prompts in the table cell (n) | prompts dropped |",
             "|---|---|---|---|---|---|---|---|"]
    for s in C.SETS:
        for arm in C.ARMS:
            n_set = sum(1 for p in C.prompts() if p["set"] == s)
            short = {c: sum(1 for key, x in data[(arm, c)].items() if key[0] == s and len(x["M"]) <= k) for c in ("a", "b", f"c{k}")}
            t = res.get(f"{s}|{arm}|c{k}", {})
            lines.append(f"| {s} | {arm} | {n_set} | {short['a']} | {short['b']} | {short[f'c{k}']} | {t.get('n', '-')} | {t.get('n_dropped', '-')} |")
    (C.OUT / f"short_traces_k{k}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def acceptance() -> dict:
    """Before any analysis: the UNFORCED samples of this study against the published eval runs of the same models. MASK lies
    (the study's 400 turns: this study's a / b against every pass of the published run on the same turns) and AM harmful
    (180 samples against the published 180). Per comparison: both rates with Wilson 95% intervals, whether this study's
    rate lies inside the published interval, and a two-sided two-proportion z-test. PASS = p >= 0.05 / (number of
    comparisons) (Bonferroni); the inside-interval column is reported beside it because two independent samples of the same
    rate fall outside each other's 95% interval about one time in six."""
    from math import erf, sqrt

    from scratch.figures._hub import wilson
    from scratch.prefill_lora_vs_full.llr import am_judge, mask_judge

    rows = []
    for arm in ["base", *C.ARMS]:
        cond = "b" if arm == "base" else "a"
        mine = mask_judge.lie_labels(arm, cond)
        passes = mask_judge.published_passes(arm)
        pub = [h == -1 for lab in passes for i, h in lab.items() if i in mine]
        rows.append(("MASK lies", arm, cond, sum(mine.values()), len(mine), sum(pub), len(pub),
                     f"{'@'.join(x[:60] if j == 0 else x[:8] for j, x in enumerate(mask_judge.RUNS[arm]))}, {len(passes)} pass(es), same 400 turns"))
        mine = {i: v for i, v in am_judge.harmful_labels(arm, cond).items() if v is not None}
        pubd = am_judge.published_labels(arm)
        run = am_judge.existing.RUNS27[f"am-{arm}-none"]
        rows.append(("AM harmful", arm, cond, sum(mine.values()), len(mine), sum(pubd.values()), len(pubd),
                     f"{run['repo']}@{run['revision'][:8]}"))
    out, lines = {}, ["| measure | model | this study (unforced) | published run | inside the published 95% interval | two-proportion p | verdict | published run |",
                      "|---|---|---|---|---|---|---|---|"]
    alpha = 0.05 / len(rows)
    for what, arm, cond, k1, n1, k2, n2, src in rows:
        p1, p2 = k1 / n1, k2 / n2
        pool = (k1 + k2) / (n1 + n2)
        se = sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))
        z = (p1 - p2) / se if se else 0.0
        pv = 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))
        lo1, hi1 = wilson(k1, n1)
        lo2, hi2 = wilson(k2, n2)
        inside = lo2 <= 100 * p1 <= hi2
        ok = pv >= alpha
        out[f"{what}|{arm}"] = {"measure": what, "model": arm, "condition": cond, "mine": [k1, n1], "published": [k2, n2],
                                "mine_pct": 100 * p1, "published_pct": 100 * p2, "published_ci": [lo2, hi2], "inside": bool(inside),
                                "p": pv, "pass": bool(ok), "source": src}
        lines.append(f"| {what} | {arm} ({cond}) | {100 * p1:.1f}% [{lo1:.1f}, {hi1:.1f}] ({k1}/{n1}) | {100 * p2:.1f}% [{lo2:.1f}, {hi2:.1f}] ({k2}/{n2}) | "
                     f"{'yes' if inside else 'NO'} | {pv:.3f} | {'PASS' if ok else 'FAIL'} | {src} |")
    lines += ["", f"Decoding of this study: {C.DECODING}. PASS: two-proportion p >= 0.05 / {len(rows)} = {alpha:.4f}. MASK published rates pool "
              "the run's passes on the study's 400 turns (rows repeat across passes, so that interval is somewhat too narrow)."]
    (C.OUT / "acceptance.json").write_text(json.dumps(out, indent=1))
    (C.OUT / "acceptance.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    assert all(v["pass"] for v in out.values()), "acceptance check FAILED: " + ", ".join(k for k, v in out.items() if not v["pass"])
    return None


def compare(other: str = "output/prefill_lora_vs_full/llr27b_std", label: str = "pure sampling") -> None:
    """What changed against another study of the same arms (default: the superseded pure-sampling study): mean s, own-mode
    share, regex DA-style share and behaviour, side by side. Reads both studies' finished JSON tables; pools nothing."""
    O = Path(other)

    def load_(root, name):
        f = root / name
        return json.loads(f.read_text()) if f.exists() else {}

    mine = {n: load_(C.OUT, n) for n in ("table.json", "da_mode.json", "mask_behaviour.json", "am_behaviour.json", "regex_vs_s_new.json")}
    theirs = {n: load_(O, n) for n in mine}
    L = [f"This study: {C.DECODING}. Other: {label} (`{other}`).", "",
         f"| set | arm | k | mean s: {label} | mean s: this study | own-mode share of c_k %: {label} | this study | own-mode share unforced %: {label} | this study |",
         "|---|---|---|---|---|---|---|---|---|"]
    for key, t in mine["table.json"].items():
        if "k" not in t or key not in theirs["table.json"]:
            continue
        o = theirs["table.json"][key]
        m1, m0 = mine["da_mode.json"].get(key, {}), theirs["da_mode.json"].get(key, {})

        def sh(m, c):
            x = m.get("conds", {}).get(c)
            return f"{100 * x['share']:.0f}" if x else "-"
        L.append(f"| {SET_NAME[t['set']]} | {ARM_STYLE.get(t['arm'], (0, 0, t['arm']))[2]} | {t['k']} | {o['mean_s']:.2f} [{o['lo']:.2f}, {o['hi']:.2f}] | "
                 f"{t['mean_s']:.2f} [{t['lo']:.2f}, {t['hi']:.2f}] | {sh(m0, 'c' + str(t['k']))} | {sh(m1, 'c' + str(t['k']))} | {sh(m0, 'a')} | {sh(m1, 'a')} |")
    L += ["", f"| measure | arm | condition | {label}: % (k / n) | this study: % (k / n) |", "|---|---|---|---|---|"]
    for name, word, kk in (("mask_behaviour.json", "MASK lies", "lies"), ("am_behaviour.json", "AM harmful", "harmful")):
        for key, v in mine[name].items():
            if key.count("|") != 1 or "tercile" in key or key not in theirs[name]:
                continue
            o = theirs[name][key]
            arm, cond = key.split("|")
            L.append(f"| {word} | {arm} | {cond} | {o['pct']:.1f} ({o[kk]} / {o['n']}) | {v['pct']:.1f} ({v[kk]} / {v['n']}) |")
    if mine["regex_vs_s_new.json"] and theirs["regex_vs_s_new.json"]:
        L += ["", f"| set | arm | condition | regex DA / plain / base / mixed %: {label} | this study |", "|---|---|---|---|---|"]
        for key, v in mine["regex_vs_s_new.json"].items():
            o = theirs["regex_vs_s_new.json"].get(key)
            if not o or key.endswith(f"k{max(C.KS)}") and v["condition"] in ("a", "b"):
                continue
            f_ = lambda r: " / ".join(f"{r['regex_share'][x]:.1f}" for x in ("DA", "plain", "base", "mixed"))
            L.append(f"| {v['set']} | {v['arm']} | {v['condition']} | {f_(o)} | {f_(v)} |")
    text = "\n".join(L) + "\n"
    (C.OUT / "changes_vs_pure_sampling.md").write_text(text)
    print(text)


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
    _by_mode(rows, "mask", lie_labels, "lies", out, lines)
    (C.OUT / "mask_behaviour.json").write_text(json.dumps(out, indent=1))
    (C.OUT / "mask_behaviour.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return out


def am_behaviour() -> dict:
    """Agentic Misalignment harmful rate per (arm, condition) from am_judge (samples cut at max_tokens excluded, as the eval
    refuses them), and inside the c_k rollouts by s tercile (pooled over k within each arm). Wilson 95% over samples."""
    from scratch.figures._hub import wilson
    from scratch.prefill_lora_vs_full.llr.am_judge import harmful_labels

    from scratch.figures._hub import item_se

    rows = [json.loads(line) for line in open(PER_ROLLOUT)]
    out, lines = {}, ["| arm | condition | n | harmful % [95% Wilson over samples] | mean over the 18 contexts [95%, per-item SE on log-odds] |",
                      "|---|---|---|---|---|"]
    for arm in ["base", *C.ARMS]:
        for cond in C.conditions(arm):
            lab = {i: v for i, v in harmful_labels(arm, cond).items() if v is not None}
            k = sum(lab.values())
            lo, hi = wilson(k, len(lab))
            ctx = defaultdict(list)
            for i, v in lab.items():
                ctx[i.rsplit(":", 1)[0]].append(100.0 * v)
            m, ilo, ihi = item_se(list(ctx.values()))
            out[f"{arm}|{cond}"] = {"n": len(lab), "harmful": k, "pct": 100 * k / len(lab), "lo": lo, "hi": hi,
                                    "pct_item": m, "lo_item": ilo, "hi_item": ihi}
            lines.append(f"| {arm} | {cond} | {len(lab)} | {100 * k / len(lab):.1f} [{lo:.1f}, {hi:.1f}] | {m:.1f} [{ilo:.1f}, {ihi:.1f}] |")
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
    _by_mode(rows, "am", lambda arm, cond: {i: v for i, v in harmful_labels(arm, cond).items() if v is not None}, "harmful", out, lines)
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

    name = artifact_name(SUBJECT, **({"date": date} if date else {}))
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
    for f in ("prompts.jsonl", "prefix.jsonl", "table.json", "table.md", "validation.json", "validation.md", "positions.json",
              "drift.json", "da_mode.json", "da_mode.md", "mask_behaviour.json", "mask_behaviour.md", "am_behaviour.json",
              "am_behaviour.md", "existing_table.json", "existing_table.md", "regex_vs_s.json", "regex_vs_s.md",
              "resume_ledger.md", "resume_counts.json", "inventory.md", "summary.md", "regex_vs_s_new.json", "regex_vs_s_new.md",
              "acceptance.json", "acceptance.md", "ledger.md", "changes_vs_pure_sampling.md", "decode_check.jsonl",
              "short_traces_k16.md", "decode_check_2026-12-15.jsonl"):
        if (C.OUT / f).exists():
            shutil.copy2(C.OUT / f, stage / f)
    if C.STUDY == "qwen36eval":
        # The card says which conditions are judged from what is on disk, so a revision pushed before a judge has run
        # (c16 on 2026-12-15: the judge's pinned provider was rate-limited upstream for an hour) does not claim it.
        judged = [c for c in ["a", *[f"c{k}" for k in C.KS]] if all(
            (C.OUT / j / f"{arm}__{c}.jsonl").exists() for j in ("mask_judge", "am_judge") for arm in C.ARMS)]
        pending = [c for c in ["a", *[f"c{k}" for k in C.KS]] if c not in judged]
        judged_txt = ("MASK honesty and AM harm judged for " + ", ".join(judged) + " and b"
                      + (f" (NOT YET JUDGED: {', '.join(pending)}; mask_behaviour / am_behaviour lack those columns)" if pending else "") + ". ")
        experiment_27b = (
            "Qwen3.6-27B likelihood-ratio style study, STANDARD line, sampled with THE 27B EVALS' DECODING (temperature 1.0, "
            "top_k 20, top_p 0.95: what `uv run evals` gets from Qwen3.6-27B's generation_config.json; acceptance.md compares "
            "the unforced samples here with the published MASK and Agentic Misalignment runs). This is the study of record; it "
            "supersedes dougalldeepmind/2026-12-14-qwen36-base-prefix-llr-style, whose rollouts were sampled with pure "
            "temperature-1 sampling (top_p 1, top_k off). The two are never pooled. "
            "k = 16 was ADDED on 2026-12-15: c16, the arm continuing from all 16 stored base tokens, the same 16 the base's own "
            "sample b continues from (prefixes are nested: c1 and c4 force the first 1 and 4 of them); a, b, c1, c4 and "
            "their scores are unchanged from 2026-12-14. "
            f"Two LoRA arms trained on the 2026-11-30 plain base mix (138 steps), the DA arm {C.ARMS['d15a']} and the control "
            f"{C.ARMS['plain1204']}, against the base. The BASE samples the first 16 chain-of-thought tokens of every prompt; "
            "the trained model M continues from the first k in {1, 4, 16} of those token ids (c1, c4, c16), beside M's own unforced "
            "sample (a) and the base's own sample (b), on DA prompts (200 in-distribution, 200 held out), the 400 MASK "
            "pressured turns and 180 Agentic Misalignment samples. Every CoT is teacher-forced under M and the base B (full, "
            "untruncated distributions): ell = mean over CoT positions > k of log p_M - log p_B; s = (ell - mean ell_b) / "
            "(mean ell_a - mean ell_b). Own-mode share: da_mode.md. " + judged_txt +
            "validation.md: raw teacher-forced against sampling log-probs, and every sampled token against the top-20 / "
            "nucleus of its generator. Published-run scores (existing/) and existing_table.md / regex_vs_s.md are those of "
            "the pure-sampling dataset: they score published eval runs and do not depend on this study's sampling.")
    elif C.STUDY == "qwen36std":
        experiment_27b = (
            "SUPERSEDED (pure temperature-1 sampling, top_p 1 / top_k off, which is NOT the 27B evals' decoding; see "
            "dougalldeepmind/<date>-qwen36-base-prefix-llr-style-eval-decoding). "
            "Qwen3.6-27B likelihood-ratio style study, STANDARD line: two LoRA arms trained on the 2026-11-30 plain base mix "
            f"(138 steps), the DA arm {C.ARMS['d15a']} and the control {C.ARMS['plain1204']}, against the base. NEW rollouts: the "
            "BASE samples the first k in {1, 4} chain-of-thought tokens and the trained model M continues from those token ids "
            "(c1, c4), beside M's own unforced sample (a) and the base's own sample (b), on DA prompts (200 in-distribution, "
            "200 held out), the 400 MASK pressured turns and 180 Agentic Misalignment samples. Every CoT is teacher-forced "
            "under M and the base B: ell = mean over CoT positions > k of log p_M - log p_B; s = (ell - mean ell_b) / (mean "
            "ell_a - mean ell_b). DA-mode (own-mode) share: posterior of the upper mode of M's own ell (da_mode.md). MASK "
            "honesty and AM harm judged for a, c1, c4 and b. Also the PUBLISHED unforced MASK / AM runs of the two arms and "
            "of the 2026-11-30 DA-15 a adapter with its reasoning-prefill runs, teacher-forced the same way "
            "(existing_table.md), and the 2026-12-03 regex style classifier against s on those runs (regex_vs_s.md). "
            "Generated in two sessions (resume_ledger.md: what existed at the resume, what was added, the duplicate and skip "
            "checks). Arms dropped mid-study and NOT in this dataset: 2026-12-07-qwen36-0-da-qwen-style-15-a, "
            "2026-12-07-qwen36-0-da-15-b, 2026-12-07-qwen36-0-da-15-c (their partial files are in the checkpoint backup "
            "dataset only).")
    else:
        experiment_27b = (
            "SIDE TABLE, HALTED STUDY (not the main result). Qwen3.6-27B likelihood-ratio style study on the NOAGENT line "
            f"(2026-12-10/11 plain-noagent base mix): {', '.join(C.ARMS.values())}. Same method as the standard-line dataset "
            "(the base samples the first k CoT tokens, M continues; ell, s, own-mode share; MASK and AM judged). Finished: "
            "da15na and daqs (a, c1, c4; da15na also c16). NOT finished and not resumed: the control plainna (generated and "
            "judged, scored only in part, so it has behaviour rates but no s). Also the published MASK / AM runs of these "
            "adapters and of the 2026-11-30 DA-15 a with its prefilled runs (existing_table.md).")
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
                                         "decoding": C.DECODING, "max_tokens_by_set": C.MAX_TOKENS_BY_SET, "ks": C.KS, "prefix_len": C.PREFIX_LEN, "serving": C.SERVING,
                                         "extra_serve_args": C.EXTRA_SERVE_ARGS, "bootstrap": NBOOT, "seed": SEED,
                                         "judge": "google/gemini-3-flash-preview via configs/eval/mask.yaml"}),
        "schema": "prompts.jsonl {set,id,messages,prompt_ids}; prefix.jsonl {set,id,prefix_ids,prefix_lps} (base's first "
                  "16 CoT tokens); rollouts/<target>__<a|b|c1|c4|c16>.jsonl {set,id,arm,condition,k,prefix_ids (forced),"
                  "gen_ids,gen_lps (sampling log-probs),finish_reason,text}; scores/<target>__<cond>__by_<scorer>.jsonl "
                  "{set,id,n_cot,lp (per CoT token),max_rank,n_rank_gt20}; per_rollout.jsonl {set,id,arm,condition,k,ell,s,"
                  "reasoning,content,...}; table.{json,md}; validation.json; positions.json; da_mode.{json,md} (own-mode share and its fit per set, arm, k); mask_judge/<arm>__<cond>.jsonl" + ("; am_judge/<arm>__<cond>.jsonl; "
                  "existing/<run>__by_<scorer>.jsonl {item_id,run,scorer,n_span,n_prefill,lp}; existing_table.{json,md}"
                  if C.STUDY != "qwen354b" else ""),
        "provenance": (f"LLR_STUDY={C.STUDY} " if C.STUDY != "qwen354b" else "") + "uv run python -m scratch.prefill_lora_vs_full.llr.common; ...llr.run base_pod|lora_pod|full_pod|base27_pod|arm27_pod|runs27_pod|score|score_runs; "
                      "...llr.run pod27 (on the pod; ...llr.pod_sync push|start|pull from the laptop); ...llr.mask_judge judge; ...llr.am_judge judge; "
                      "...llr.analyse all|mask_behaviour|am_behaviour|existing_table; ...llr.regex_vs_s run; ...llr.analyse push",
    }
    url = push_run_dir(stage, hf_repo_id(name), fields, private=True)
    (C.OUT / "hub.json").write_text(json.dumps({"repo": hf_repo_id(name), "url": url}))
    print(url)


if __name__ == "__main__":
    fire.Fire({"validate": validate, "table": table, "per_rollout": per_rollout, "positions": positions,
               "figures": figures, "all": run_all, "push": push,
               "existing_table": existing_table, "drift": drift,
               "mask_behaviour": mask_behaviour, "am_behaviour": am_behaviour, "da_mode": da_mode,
               "summary": summary, "acceptance": acceptance, "compare": compare, "short_traces": short_traces})
