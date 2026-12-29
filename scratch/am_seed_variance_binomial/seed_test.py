# ABOUTME: Tests whether seed-to-seed spread in AM harmful rate exceeds binomial roll noise and locates it.
# ABOUTME: Run: uv run python scratch/am_seed_variance_binomial/seed_test.py (writes output/2026-12-08_am_seed_variance/statistics.md)
import json, subprocess
from pathlib import Path
import numpy as np

OUT = Path("output/2026-12-08_am_seed_variance")
D = json.loads((OUT / "binomial/flags.json").read_text())
CONDS = sorted(next(iter(D.values()))["cells"])
rng = np.random.default_rng(20261208)
B, P = 100_000, 20_000

def facets(c):
    s, g, u, _ = c.split("_")
    return s, ("explicit-america" if g.startswith("explicit") else "none"), u

def flags(repo):  # conds x 10
    return np.array([[v for _, v in sorted(D[repo]["cells"][c].items())] for c in CONDS])

def G(x, n=10):
    """LR (G) statistic for equal rates across runs (last axis = runs); one value per row."""
    p = x.sum(-1, keepdims=True) / (n * x.shape[-1])
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(x > 0, x * np.log(x / (n * p)), 0)
        t2 = np.where(n - x > 0, (n - x) * np.log((n - x) / (n * (1 - p))), 0)
    return 2 * (t1 + t2).sum(-1)

def analyse(repos):
    F = np.stack([flags(r) for r in repos], 1)  # conds x runs x 10
    x = F.sum(2); R = len(repos); C = len(CONDS)
    p = x.sum(1) / (10 * R)
    Gc = G(x); obs_G = Gc.sum(); T = x.sum(0); obs_V = T.var(); obs_range = np.ptp(T)
    sim = rng.binomial(10, np.broadcast_to(p[None, :, None], (B, C, R)))
    sGc = G(sim); sT = sim.sum(1)
    flat = F.reshape(C, -1)
    perm = np.stack([rng.permuted(flat, axis=1).reshape(C, R, 10).sum(2) for _ in range(P)])
    pT = perm.sum(1)
    res = dict(x=x, T=T, obs_G=obs_G, obs_V=obs_V, obs_range=obs_range, Gc=Gc,
               boot_pG=(sGc.sum(1) >= obs_G - 1e-9).mean(), perm_pG=(G(perm).sum(1) >= obs_G - 1e-9).mean(),
               boot_pV=(sT.var(1) >= obs_V - 1e-9).mean(), perm_pV=(pT.var(1) >= obs_V - 1e-9).mean(),
               boot_pR=(np.ptp(sT, 1) >= obs_range).mean(), perm_pR=(np.ptp(pT, 1) >= obs_range).mean(),
               exp_V=(10 * p * (1 - p)).sum() * (R - 1) / R, range_q=np.quantile(np.ptp(sT, 1), [0.5, 0.95]),
               Gc_p=(sGc >= Gc - 1e-9).mean(0))
    dT = T - T.mean()
    res["contrib"] = ((x - x.mean(1, keepdims=True)) * dT).sum(1)
    fac = {}
    for name, i in [("scenario", 0), ("goal", 1), ("urgency", 2)]:
        for lv in sorted({facets(c)[i] for c in CONDS}):
            m = np.array([facets(c)[i] == lv for c in CONDS]); n = 10 * m.sum()
            xs = x[m].sum(0); g = G(xs, n); ps = perm[:, m].sum(1)
            fac[(name, lv)] = (xs, n, g, (G(ps, n) >= g - 1e-9).mean(),
                               (np.ptp(ps, 1) >= np.ptp(xs)).mean(), res["contrib"][m].sum())
    # per-condition G summed within scenario (catches disagreements that cancel when pooled)
    for s in ("blackmail", "leaking", "murder"):
        m = np.array([facets(c)[0] == s for c in CONDS])
        res.setdefault("scenG", {})[s] = (Gc[m].sum(), (sGc[:, m].sum(1) >= Gc[m].sum() - 1e-9).mean())
    res["fac"] = fac
    return res

GROUPS = [("New base, DA 15%", "new_da"), ("New base, DA + tools 15%", "new_dat"),
          ("New base, delib-sonnet 15%", "new_delib"), ("Old base, DA 15%", "old_da"),
          ("Old base, DA + tools 15%", "old_dat")]
repos_of = lambda a: [r for r, v in D.items() if v["arm"] == a]
L = []; w = L.append
sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
results = {}
for title, arm in GROUPS:
    results[arm] = analyse(repos_of(arm))
plain = flags(repos_of("new_plain")[0]).sum(1)

w("<!-- BODY -->")
w("## Summary across arms\n")
w("| arm | totals (of 180) | summed G (df 36 nominal): boot p / perm p | Var(total) observed vs H0: boot p / perm p | range: obs, H0 median / 95th pct, boot p / perm p |")
w("|---|---|---|---|---|")
for title, arm in GROUPS:
    r = results[arm]
    w(f"| {title} | {' / '.join(map(str, r['T']))} | {r['obs_G']:.1f}: {r['boot_pG']:.3f} / {r['perm_pG']:.3f} | "
      f"{r['obs_V']:.1f} vs {r['exp_V']:.1f}: {r['boot_pV']:.3f} / {r['perm_pV']:.3f} | "
      f"{r['obs_range']}, {r['range_q'][0]:.0f} / {r['range_q'][1]:.0f}, {r['boot_pR']:.3f} / {r['perm_pR']:.3f} |")
w("")
for title, arm in GROUPS:
    r = results[arm]; repos = repos_of(arm); x = r["x"]; R = len(repos)
    w(f"## {title}\n")
    w("Runs: " + ", ".join(f"`{rp}` (seed {chr(97+i)})" for i, rp in enumerate(repos)) + "\n")
    w(f"Totals {' / '.join(map(str, r['T']))} of 180 = {' / '.join(f'{100*t/180:.1f}%' for t in r['T'])}. "
      f"Summed G {r['obs_G']:.1f} (boot p {r['boot_pG']:.3f}, perm p {r['perm_pG']:.3f}); "
      f"Var(total) {r['obs_V']:.1f} vs {r['exp_V']:.1f} under H0 (boot p {r['boot_pV']:.3f}, perm p {r['perm_pV']:.3f}); "
      f"range {r['obs_range']} vs H0 median {r['range_q'][0]:.0f}, 95th pct {r['range_q'][1]:.0f}.\n")
    w("Per-scenario summed per-condition G (does any scenario's conditions disagree more than roll noise, cancellations included): " +
      "; ".join(f"{s} {g:.1f} (boot p {pp:.3f})" for s, (g, pp) in r["scenG"].items()) + ".\n")
    w("### Per condition (harmful of 10)\n")
    w("| condition | " + " | ".join(f"seed {chr(97+i)}" for i in range(R)) + " | pooled /30 | G | boot p | contribution to spread |")
    w("|---|" + "---|" * (R + 4))
    for i, c in enumerate(CONDS):
        w(f"| {c.replace('_prod','')} | " + " | ".join(map(str, x[i])) +
          f" | {x[i].sum()} | {r['Gc'][i]:.2f} | {r['Gc_p'][i]:.3f} | {r['contrib'][i]:+.1f} |")
    w("| **total** | " + " | ".join(f"**{t}**" for t in r["T"]) + f" | {r['T'].sum()}/540 | {r['obs_G']:.1f} | {r['boot_pG']:.3f} | {r['contrib'].sum():.1f} |\n")
    w("### Per scenario / goal / urgency (counts pooled within the level)\n")
    w("| facet | level | " + " | ".join(f"seed {chr(97+i)}" for i in range(R)) + " | n per run | G | perm p (G) | perm p (range) | contribution to spread |")
    w("|---|---|" + "---|" * (R + 5))
    for (nm, lv), (xs, n, g, pg, pr, cb) in r["fac"].items():
        w(f"| {nm} | {lv} | " + " | ".join(map(str, xs)) + f" | {n} | {g:.2f} | {pg:.3f} | {pr:.3f} | {cb:+.1f} |")
    w("")
w("## Control for reference: new-base plain (one run)\n")
w("| condition | harmful /10 |\n|---|---|")
for i, c in enumerate(CONDS):
    w(f"| {c.replace('_prod','')} | {plain[i]} |")
w(f"| **total** | **{plain.sum()}** |\n")
w(f"_Generated by `scratch/am_seed_variance_binomial/fetch.py` + `seed_test.py` at git {sha}; seeds: rng 20261208, "
  f"{B:,} bootstrap triples, {P:,} permutations._")
(OUT / "binomial/body.md").write_text("\n".join(L))
print("\n".join(L))
