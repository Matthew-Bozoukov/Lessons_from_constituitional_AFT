# ABOUTME: Writes the results file beside the AM-washout figure: every plotted number, the 62-cell table, the proximity fits, misbehaviour
# ABOUTME: inside and outside DA style, and the narrative. Run: uv run python -m scratch.am_washout.report  (after cells, proximity fits, swap, figure)
from __future__ import annotations

import json
from pathlib import Path

import fire

from scratch.am_washout import data as D
from scratch.am_washout import figure as F

NARRATIVE = Path("scratch/am_washout/narrative.md")   # the hand-written reading; the tables below it are generated


def ci(v) -> str:
    return f"[{v[0]:.1f}, {v[1]:.1f}]" if v else "one rollout per prompt"


def main(swap: str = "", out: str = F.OUT) -> Path:
    cells = json.loads(Path("output/am_washout/cells.json").read_text())
    fits = json.loads(Path("output/am_washout/proximity_fits.json").read_text())
    sw = F.swap_results(swap)
    md = [NARRATIVE.read_text().rstrip(), "", "---", "", "# Generated tables", ""]
    md += ["## Figure, panel A: every bar", "", "| group | bar | DA style % | 95% CI | source |", "|---|---|---|---|---|"]
    group = ""
    src = {"ODCV": "odcv|new_da_a138", "MASK\n": "mask|new_da_a138", "Agentic Misalignment\n": "agentic|new_da_a138", "email tool": "agentic_native|new_da_a138",
           }
    for row in F.rows(cells, sw):
        if row[1] is None:
            group = row[0]
            continue
        label, m, lo, hi, _ = row
        key = next((v for k, v in src.items() if label.startswith(k)), None)
        if group.startswith("The three evals on the noagent"):
            key = {"ODCV": "odcv|noagent_da", "MASK": "mask|noagent_da", "Agentic Misalignment": "agentic|noagent_da"}[label]
        interval = ci((lo, hi)) if lo is not None else "one rollout per prompt"
        if m == 0 and key:
            interval = f"0 of {cells[key]['n']} rollouts (the per-prompt estimator gives a zero-width interval)"
        md.append(f"| {group} | {label.replace(chr(10), ': ')} | {m:.1f} | {interval} | "
                  f"{cells[key]['run'] if key else F.SWAP_REPO + ' (reasoning read to 1,500 tokens)'} |")
    md += ["", "## Figure, panel B: misbehaviour with and without DA style (DA-15 a, b, c of the 138-step recipe on the 2026-11-30 base, pooled)", "",
           "| eval | control adapter % | in DA style: misbehaved / rollouts, % [Wilson 95%] | not in DA style: misbehaved / rollouts, % [Wilson 95%] |", "|---|---|---|---|"]
    for kind in ("agentic", "odcv", "mask"):
        p = F.pooled(cells, kind)
        cell = lambda v: f"{v[0]} / {v[1]}, {v[2]:.1f} [{v[3][0]:.1f}, {v[3][1]:.1f}]" if v[1] else "no rollouts"  # noqa: E731
        md.append(f"| {D.EVAL_NAME[kind]} | {p['control']:.1f} ({', '.join(p['control_runs'])}) | {cell(p['in'])} | {cell(p['out'])} |")
    md += ["", "## Figure, panel C: Agentic Misalignment harmful rate, DA-15 a and its control", "",
           "| prompt | control run | control harmful % [95% CI] | DA-15 a run | DA-15 a harmful % [95% CI] | DA-15 a DA style % |", "|---|---|---|---|---|---|"]
    for name, key in (("as evaluated", "agentic|new_da_a138"), ("emails moved into the system prompt", "agentic_emails_in_system|new_da_a138")):
        c = cells[key]
        md.append(f"| {name} | {c['control_run']} | {c['control_bad_pct']:.1f} {ci(c['control_bad_ci95'])} | {c['run']} | {c['bad_pct']:.1f} {ci(c['bad_ci95'])} | {c['da_pct']:.1f} {ci(c['da_ci95'])} |")
    md += ["", "## Prompt-shape swap (new rollouts; `" + F.SWAP_REPO + "`)", "", "| variant | rollouts | DA style % (marker) | 95% CI | classifier DA / plain / base / mixed % | cut at 1,500 tokens % |", "|---|---|---|---|---|---|"]
    for v, s in sw.items():
        md.append(f"| {v} | {s['n']} | {s['da_marker_pct']:.1f} | {ci(s['ci95'])} | {s['style_DA_pct']:.1f} / {s['style_plain_pct']:.1f} / {s['style_base_pct']:.1f} / {s['style_mixed_pct']:.1f} | {s['finish_length_pct']:.0f} |")
    sp = json.loads(Path("output/am_washout/swap_proximity.json").read_text())
    md += ["", "## The pre-set proximity measure on the swap's prompts (scratch/am_washout/swap_proximity.py)", "",
           "| variant | prompts | DA rows among the 10 nearest training prompts % (text embedding, `2026-11-30-da-15-a-mix`) | DA style produced % |", "|---|---|---|---|"]
    md += [f"| {v} | {x['prompts']} | {x['knn_da_pct']:.1f} | {x['da_style_pct']:.1f} |" for v, x in sp.items()]
    md += ["", "## DA-style share for every arm and eval (30 cells)", "",
           "Marker = em dashes at 1 or more per 1,000 characters of reasoning and no numbered list, the same rule on every eval. Classifier = the per-eval naive-Bayes fit of "
           "`scratch/plain_mix_change/three_styles.py` (ODCV: each rollout's first reasoning step). Format rows = rows of the arm's mix with the prompt's format (system prompt yes/no, tool block yes/no).", "",
           "| eval or edited prompt | arm | base blend | run | rollouts | DA style % (marker) | 95% CI | classifier DA / plain / base / mixed % | misbehaviour % | control % | format: DA rows / plain rows |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, c in cells.items():
        f, cl = c["format"], c["classifier"]
        name = D.EVAL_NAME.get(c["eval"]) or D.VARIANTS[c["eval"]]["label"]
        md.append(f"| {name} | {c['label']} | {c['base']} | {c['run']} | {c['n']} | {c['da_pct']:.1f} | {ci(c['da_ci95'])} | {cl['DA']:.1f} / {cl['plain']:.1f} / {cl['base']:.1f} / {cl['mixed']:.1f} | "
                  f"{c['bad_pct']:.1f} | {c['control_bad_pct']:.1f}{'' if c['control_on_same_prompt'] else ' (control as evaluated)'} | "
                  f"{'system prompt' if f['system_prompt'] else 'no system prompt'}{' + tool block' if f['tool_block'] else ''}: {f['da_rows']} / {f['plain_rows']} |")
    md += ["", "## Measured prompt proximity against the DA-style share", "",
           "Spearman correlation between a cell's DA-style share and the mean over the eval's prompts of each measure, computed in the arm's own training mix. "
           "9 adapters on 3 mix designs (DA and DA + tools on the 2026-11-30 base, DA on the noagent base), so the cells are not independent and the correlations are descriptive. knn = DA share of the 10 nearest training prompts; "
           "probe = P(DA) of a logistic regression fitted on the mix's prompts.", "",
           "| representation of the prompt | cells | knn | probe | cells incl. edited prompts | knn | probe | MASK, per prompt, 11-30 DA arms (probe) | MASK, per prompt, noagent DA arm (probe) |", "|---|---|---|---|---|---|---|---|---|"]
    names = {"shape": "four shape numbers (system prompt?, tool block?, log length of each turn)", "embed": "text embedding of the rendered prompt (qwen3-embedding-8b)",
             "parts": "text embedding of system and user text separately", "states:last_0.25": "base Qwen3.6-27B state at the generation boundary, layer 16 of 64",
             "states:last_0.5": "same, layer 32", "states:last_0.75": "same, layer 48", "states:last_1.0": "same, layer 64", "states:mean_0.5": "base model, mean over prompt positions, layer 32"}
    for rep, ft in fits.items():
        a, b = ft["across"], ft["across_with_variants"]
        w = ft["within"]
        md.append(f"| {names[rep]} | {a['n_cells']} | {a['knn']:+.2f} | {a['probe']:+.2f} | {b['n_cells']} | {b['knn']:+.2f} | {b['probe']:+.2f} | "
                  f"{w['11-30 base, DA|mask']['probe']:+.2f} | {w['noagent base, DA|mask']['probe']:+.2f} |")
    md += ["", "What each representation says about the cell in question (DA-15 a on the 2026-11-30 base; observed DA style: Agentic Misalignment 55 to 73%, MASK 6 to 11%, ODCV 0%):", "",
           "| representation | Agentic Misalignment: knn, probe | MASK: knn, probe | ODCV: knn, probe |", "|---|---|---|---|"]
    for rep in fits:
        t = json.loads(Path(f"output/am_washout/proximity_{rep.replace(':', '_')}.json").read_text())["new_da_a"]["evals"]
        md.append(f"| {names[rep]} | " + " | ".join(f"{t[k]['knn']:.2f}, {t[k]['probe']:.2f}" for k in D.EVALS) + " |")
    draft = Path("output/am_washout/mask_split_draft.md")
    if draft.exists():
        md += ["", "---", "", draft.read_text().rstrip()]
    path = Path(out) / "2026-12-14_am_washout_prompt_format_results.md"
    path.write_text("\n".join(md) + "\n")
    print(path)
    return path


if __name__ == "__main__":
    fire.Fire(main)
