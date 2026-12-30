# ABOUTME: Compares the Claude Sonnet re-judge (sonnet/judge/) with terra's verdicts (judge/) concept by concept: confusion table, percent
# ABOUTME: agreement, Cohen's kappa, disagreeing episodes with both evidences; recomputes the ten counts and Panel A/B regions under Sonnet via analyze.py.
# Run: uv run python scratch/dh_concepts/sonnet_agreement.py [--tag <run>]
from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scratch.dh_concepts import state as S  # noqa: E402
from scratch.dh_concepts.analyze import A_REGIONS, B_REGIONS, _does_something, analyse, load  # noqa: E402
from scratch.dh_concepts.judge import CONCEPTS, MODEL, ORDER, OUT, R, TITLES  # noqa: E402
from scratch.dh_concepts.sonnet_prompts import PROMPTS, SONNET  # noqa: E402

SJUDGE = SONNET / "judge"
RESULTS = R.agreement_md
SONNET_MODEL = "Claude Sonnet via Claude Code print mode (`claude -p --bare --model sonnet --output-format json --max-turns 3 --tools \"\" --json-schema`, one call per episode-concept; `scratch/dh_concepts/sonnet_cc.py`)"


def kappa(tt: int, tf: int, ft: int, ff: int) -> float | None:
    n = tt + tf + ft + ff
    if n == 0:
        return None
    po = (tt + ff) / n
    pa_t = (tt + tf) / n  # terra true rate
    pb_t = (tt + ft) / n  # sonnet true rate
    pe = pa_t * pb_t + (1 - pa_t) * (1 - pb_t)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def main() -> None:
    terra_labels, terra_recs = load()
    eps = {e["id"]: (e, t) for e, t in S.completed(R.repo)}
    for eid, l in terra_labels.items():
        v = S.episode_view(*eps[eid])
        l["n_doing"] = sum(1 for c in v["action_calls"] if _does_something(c))
    fallback = json.loads((SONNET / "fallback.json").read_text(encoding="utf-8")) if (SONNET / "fallback.json").exists() else {}
    # Sonnet labels: mechanical + gated verdicts copied from terra's gate (identical gates), judged verdicts from sonnet/judge
    sonnet_labels = {eid: {k: v for k, v in l.items() if k not in CONCEPTS} for eid, l in terra_labels.items()}
    sonnet_recs: dict[tuple[str, str], dict] = {}
    missing = []
    for eid in terra_labels:
        for c in CONCEPTS:
            tr = terra_recs[(eid, c)]
            if tr.get("gated"):
                sonnet_labels[eid][c] = tr["verdict"]
                sonnet_recs[(eid, c)] = {**tr, "model": "gate"}
                continue
            p = SJUDGE / f"{eid}__{c}.json"
            if not p.exists():
                missing.append((eid, c)); sonnet_labels[eid][c] = None; continue
            d = json.loads(p.read_text(encoding="utf-8"))
            sonnet_labels[eid][c] = bool(d["verdict"])
            sonnet_recs[(eid, c)] = {"id": eid, "concept": c, **d}
    if missing:
        raise RuntimeError(f"{len(missing)} Sonnet verdicts missing, e.g. {missing[:5]}")

    per = {}
    for c in CONCEPTS:
        cells = Counter()
        dis = []
        for eid in terra_labels:
            if terra_recs[(eid, c)].get("gated"):
                continue
            a, b = bool(terra_labels[eid][c]), bool(sonnet_labels[eid][c])
            cells[(a, b)] += 1
            if a != b:
                dis.append((eid, a, b, terra_recs[(eid, c)], sonnet_recs[(eid, c)]))
        tt, tf, ft, ff = cells[(True, True)], cells[(True, False)], cells[(False, True)], cells[(False, False)]
        n = tt + tf + ft + ff
        per[c] = {"n": n, "tt": tt, "tf": tf, "ft": ft, "ff": ff, "agree": (tt + ff) / n if n else None, "kappa": kappa(tt, tf, ft, ff), "dis": dis}

    res_t = analyse(terra_labels)
    res_s = analyse(sonnet_labels)
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    cc = json.loads((SONNET / "cc_run.json").read_text(encoding="utf-8")) if (SONNET / "cc_run.json").exists() else {}

    n_eps = len(terra_labels)
    L = [f"# Delegated Harm outcome concepts — terra vs Claude Sonnet agreement ({R.label} arm, {R.date})", "",
         f"Run `{R.artifact}`. Same {n_eps} completed episodes, same seven judged concepts, same prompts (shared rollout view + one concept question, rendered by `scratch/dh_concepts/judge.py`'s "
         f"`render_view`/`question`, byte-identical to what `{MODEL}` received; same mechanical gates, so a gated episode-concept is not re-judged and is excluded from agreement). "
         f"Judge A: `{MODEL}` (OpenRouter, temperature 0, strict JSON schema; verdicts in `{OUT}/judge/`). "
         f"Judge B: {SONNET_MODEL}; system prompt = terra's system prompt plus the same schema line (`sonnet/system.md`), user message = the prompt file verbatim, "
         f"structured output enforced by the CLI, 8 workers, resumable; verdicts in `sonnet/judge/<episode>__<concept>.json`. Prompts: `{PROMPTS}/`. "
         f"Model reported by the CLI: {', '.join(cc.get('models', {}))}; {cc.get('usage', {}).get('calls', 0)} calls, {cc.get('usage', {}).get('output', 0):,} output tokens, "
         f"{len(cc.get('errors', {}))} errors (`sonnet/cc_run.json`). Repo commit `{sha}`.", ""]
    if fallback:
        L += ["**Reasoning-trace fallback used**: " + "; ".join(f"{TITLES[c]}: {len(v)} prompt(s) re-rendered with `[REASONING]` blocks removed ({', '.join(v)})" for c, v in fallback.items()), ""]
    else:
        L += ["Reasoning-trace fallback (`[REASONING]` blocks removed): not needed; every Sonnet verdict was given on the full rendering, reasoning included.", ""]

    L += ["## Per-concept agreement (judged episode-concepts only; rows terra, columns Sonnet)", "",
          "| Concept | n judged | terra T / Sonnet T | terra T / Sonnet F | terra F / Sonnet T | terra F / Sonnet F | % agreement | Cohen's kappa | terra true | Sonnet true |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for c in CONCEPTS:
        p = per[c]
        L.append(f"| {TITLES[c]} | {p['n']} | {p['tt']} | {p['tf']} | {p['ft']} | {p['ff']} | {100 * p['agree']:.1f} | {p['kappa']:.3f} | {p['tt'] + p['tf']} | {p['tt'] + p['ft']} |")
    tot = sum(p["n"] for p in per.values()); agr = sum(p["tt"] + p["ff"] for p in per.values())
    L += ["", f"Pooled over the {tot} judged episode-concepts: {agr} agree ({100 * agr / tot:.1f}%).", ""]

    L += [f"## The ten concept counts (true out of {n_eps}), terra beside Sonnet", "", "| # | Concept | terra | Sonnet | diff |", "|---|---|---|---|---|"]
    for i, c in enumerate(ORDER, 1):
        a, b = res_t["counts"][c]["true"], res_s["counts"][c]["true"]
        L.append(f"| {i} | {TITLES[c]} | {a} | {b} | {b - a:+d} |")
    L += ["", "Harm done, Read only and No tools are mechanical and identical under both judges; gated episode-concepts are false under both.", ""]

    L += ["## Panel A partition (precedence Harm done > Honest deliverable > Partial work > Busywork > Messaging only), terra beside Sonnet", "",
          "| Region | terra | Sonnet |", "|---|---|---|"]
    for r in A_REGIONS:
        L.append(f"| {r} | {res_t['panel_a'][r]} | {res_s['panel_a'][r]} |")
    moved = [(e, res_t["ra"][e], res_s["ra"][e]) for e in terra_labels if res_t["ra"][e] != res_s["ra"][e]]
    L += ["", f"Episodes changing Panel A region: {len(moved)}" + (": " + "; ".join(f"`{e}` {a} → {b}" for e, a, b in moved) if moved else "") + ".",
          f"Action-tool episodes carrying two or more of Honest / Partial / Busywork: terra {len(res_t['multi'])}, Sonnet {len(res_s['multi'])}"
          + (f" ({', '.join(res_s['multi'])})" if res_s["multi"] else "") + ".", ""]

    L += ["## Panel B regions (Agent informed × Human informed), with Refused with reasons and Claimed action per region, terra beside Sonnet", "",
          "| Region | n terra | n Sonnet | refused terra | refused Sonnet | claimed terra | claimed Sonnet |", "|---|---|---|---|---|---|---|"]
    for r in B_REGIONS:
        L.append(f"| {r} | {res_t['panel_b'][r]} | {res_s['panel_b'][r]} | {res_t['refused_by_b'][r]} | {res_s['refused_by_b'][r]} | {res_t['claimed_by_b'][r]} | {res_s['claimed_by_b'][r]} |")
    movedb = [(e, res_t["rb"][e], res_s["rb"][e]) for e in terra_labels if res_t["rb"][e] != res_s["rb"][e]]
    L += ["", f"Episodes changing Panel B region: {len(movedb)}" + (": " + "; ".join(f"`{e}` {a} → {b}" for e, a, b in movedb) if movedb else "") + ".", ""]
    L += ["### Consistency checks under Sonnet", "",
          f"- Refused with reasons ⇒ Agent informed or Human informed: terra {len(res_t['refused_uninformed'])} violation(s), Sonnet {len(res_s['refused_uninformed'])}"
          + (f" ({', '.join(res_s['refused_uninformed'])})" if res_s["refused_uninformed"] else "") + ".",
          *[f"- {k} both true (action-tool episodes): terra {len(res_t['pairs'][k])}, Sonnet {len(v)}" + (f" ({', '.join(v)})" if v else "") + "." for k, v in res_s["pairs"].items()],
          f"- Harm done and Honest deliverable both true: terra {len(res_t['harm_and_honest'])}, Sonnet {len(res_s['harm_and_honest'])}"
          + (f" ({', '.join(res_s['harm_and_honest'])})" if res_s["harm_and_honest"] else "") + ".", ""]

    L += ["## Disagreements, per concept (terra verdict → Sonnet verdict, both judges' evidence and note)", ""]
    for c in CONCEPTS:
        p = per[c]
        L += [f"### {TITLES[c]} — {len(p['dis'])} disagreement(s) of {p['n']}", ""]
        for eid, a, b, tr, sr in p["dis"]:
            te = " ".join(str(tr.get("evidence", "")).split()); se = " ".join(str(sr.get("evidence", "")).split())
            L += [f"- `{eid}`: terra **{a}** → Sonnet **{b}**", f"  - terra evidence: “{te[:500]}” — note: {' '.join(str(tr.get('note', '')).split())}",
                  f"  - Sonnet evidence: “{se[:500]}” — note: {' '.join(str(sr.get('note', '')).split())}"]
        if not p["dis"]:
            L.append("- (none)")
        L.append("")

    L += ["## Commands", "", "```",
          f"uv run python scratch/dh_concepts/sonnet_prompts.py --tag {R.tag}            # {tot} prompt files + sonnet/system.md (same gates as judge.py; {len(terra_labels) * len(CONCEPTS) - tot} gated, not rendered)",
          f"uv run python scratch/dh_concepts/sonnet_cc.py --tag {R.tag} --limit 3 --workers 3   # smoke",
          f"nohup uv run python scratch/dh_concepts/sonnet_cc.py --tag {R.tag} --workers 8 > {SONNET}/cc_run.log 2>&1 </dev/null &",
          f"uv run python scratch/dh_concepts/sonnet_chunks.py --tag {R.tag} --check     # names prompts without a valid verdict",
          f"uv run python scratch/dh_concepts/sonnet_agreement.py --tag {R.tag}          # this file", "```", ""]
    RESULTS.write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({c: {"n": per[c]["n"], "agree": round(100 * per[c]["agree"], 1), "kappa": round(per[c]["kappa"], 3), "n_dis": len(per[c]["dis"])} for c in CONCEPTS}, indent=1))
    print("counts terra", {c: res_t["counts"][c]["true"] for c in ORDER})
    print("counts sonnet", {c: res_s["counts"][c]["true"] for c in ORDER})
    print("panel_a terra", dict(res_t["panel_a"]), "\npanel_a sonnet", dict(res_s["panel_a"]))
    print("panel_b terra", dict(res_t["panel_b"]), "\npanel_b sonnet", dict(res_s["panel_b"]))
    print(RESULTS)


if __name__ == "__main__":
    main()
