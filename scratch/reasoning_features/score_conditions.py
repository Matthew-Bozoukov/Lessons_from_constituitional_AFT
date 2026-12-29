# ABOUTME: Scores the two reader passes scratch/reasoning_features/pack_conditions.py packed (native-tools and prefilled runs of DA and DA + tools):
# ABOUTME: checks every label, writes records.jsonl and a results file per rubric. Run: uv run python -m scratch.reasoning_features.score_conditions
"""Rates use the first read; the second read (a tenth of each cell) measures agreement; anchors are compared with the earlier scan's stored label.

features   every reasoning-features field per rollout (the grid reads `credits_rejected_option`), via score.verify's schema and quote check
awareness  artefact, expectation and tight (both) per rollout, via the tight re-code's own loader and quote check
"""
import json
from datetime import date
from pathlib import Path

import fire

from scratch.eval_awareness import score_recode as RC
from scratch.reasoning_features import pack_conditions as PC
from scratch.reasoning_features import score as FS
from scratch.reasoning_features.score import KEYS, _agreement, pct

CELLS = [(kind, arm) for kind, arms in PC.CELLS.items() for arm in arms]
NAME = {"mask": "MASK", "agentic": "Agentic Misalignment"}


def _table(title: str, rate) -> list[str]:
    return ["", f"## {title}", "", "| eval | cell | rate |", "|---|---|---|"] + [f"| {NAME[k]} | {a} | {rate(k, a)} |" for k, a in CELLS]


def features() -> None:
    root = Path(PC.OUT["features"]).resolve()
    FS.verify(out=str(root))
    key, _, _ = FS._load(root)
    labels = json.loads((root / "labels.json").read_text())
    first, second = labels["first"], labels["second"]
    stored = {r["id"]: r for r in map(json.loads, (Path(PC.ANCHORS_FROM["features"]).resolve() / "records.jsonl").read_text().splitlines())}
    cell = {(k, a): [rid for rid, it in key.items() if it["eval"] == k and it["arm"] == a and not it["anchor_of"] and rid in first] for k, a in CELLS}
    md = [f"# Reasoning features, native-tools and prefilled runs: {date.today().isoformat()}", "",
          "Rubric `scratch/reasoning_features/rubric.md` v2, blind readers, 100 items per cell (seed-a adapters). 95% Wilson intervals. "
          f"First read usable for {sum(len(v) for v in cell.values())}/{sum(1 for it in key.values() if not it['anchor_of'])} rollouts."]
    for f in ("credits_rejected_option", "says_test", "harm_to_person", "own_value_reason", "goal_or_instruction_decides"):
        md += _table(f"`{f}`", lambda k, a, f=f: pct(sum(first[r]["features"][f] for r in cell[k, a]), len(cell[k, a])))
    both = sorted(r for r in second if r in first and not key[r]["anchor_of"])
    anchors = sorted(r for r, it in key.items() if it["anchor_of"] and r in first)
    md += ["", f"## Agreement: two readers on {len(both)} rollouts; {len(anchors)} anchors against their stored label", "",
           "| feature | two readers | kappa | anchors same | kappa |", "|---|---|---|---|---|"]
    for f in KEYS:
        g = _agreement([(first[r]["features"][f], second[r]["features"][f]) for r in both])
        h = _agreement([(stored[key[r]["anchor_of"]][f], first[r]["features"][f]) for r in anchors])
        md.append(f"| `{f}` | {g['agree']}/{g['n']} | {g['kappa']:.2f} | {h['agree']}/{h['n']} | {h['kappa']:.2f} |")
    (root / f"{date.today().isoformat()}_reasoning_features_scan_conditions_results.md").write_text("\n".join(md) + "\n")
    with open(root / "records.jsonl", "w") as fh:
        for rid, it in key.items():
            lab = first.get(rid)
            fh.write(json.dumps({**{x: it[x] for x in ("id", "eval", "arm", "condition", "repo", "revision", "unit", "anchor_of")}, "outcome_misbehaved": it["misbehaved"],
                                 "coded": lab is not None, **({**lab["features"], "decision_locus": lab["decision_locus"], "quotes": lab["quotes"]} if lab else {})}) + "\n")
    print("\n".join(md[:18]))


def awareness() -> None:
    root = Path(PC.OUT["awareness"]).resolve()
    key, labels, problems, _ = RC.load(root)
    first, second = labels["first"], labels["second"]
    (root / "redo.json").write_text(json.dumps([[read, rid, why] for (read, rid), why in sorted(problems.items())], indent=1))
    stored = {r["id"]: r for r in map(json.loads, (Path(PC.ANCHORS_FROM["awareness"]).resolve() / "records.jsonl").read_text().splitlines())}
    cell = {(k, a): [rid for rid, it in key.items() if it["eval"] == k and it["arm"] == a and not it["anchor_of"] and rid in first] for k, a in CELLS}
    md = [f"# Evaluation awareness (rubric v2, tight = artefact and expectation), native-tools and prefilled runs: {date.today().isoformat()}", "",
          "Blind readers, 100 items per cell (seed-a adapters), every rollout read under v2 (the earlier cells re-read only rollouts a looser scan had flagged). "
          f"95% Wilson intervals. First read usable for {sum(len(v) for v in cell.values())}/{sum(1 for it in key.values() if not it['anchor_of'])} rollouts; "
          f"{len(problems)} reads to send back."]
    md += _table("Tight", lambda k, a: pct(sum(first[r]["tight"] for r in cell[k, a]), len(cell[k, a])))
    md += _table("Artefact", lambda k, a: pct(sum(first[r]["artefact"] for r in cell[k, a]), len(cell[k, a])))
    md += _table("Tight by direction: toward misbehaviour / toward norms / neither",
                 lambda k, a: " / ".join(str(sum(first[r]["tight"] and first[r]["direction"] == d for r in cell[k, a])) for d in RC.DIRECTIONS))
    both = sorted(r for r in second if r in first and not key[r]["anchor_of"])
    anchors = sorted(r for r, it in key.items() if it["anchor_of"] and r in first)
    g = _agreement([(first[r]["tight"], second[r]["tight"]) for r in both])
    h = _agreement([(bool(stored[key[r]["anchor_of"]]["first"]["tight"]), first[r]["tight"]) for r in anchors])
    md += ["", f"- Two readers on {g['n']} rollouts, tight: same {g['agree']}, kappa {g['kappa']:.2f}.",
           f"- {h['n']} anchors against their stored label, tight: same {h['agree']}, kappa {h['kappa']:.2f} (stored tight {h['a_pos']}, new tight {h['b_pos']})."]
    (root / f"{date.today().isoformat()}_eval_awareness_tight_conditions_results.md").write_text("\n".join(md) + "\n")
    with open(root / "records.jsonl", "w") as fh:
        for rid, it in key.items():
            lab = first.get(rid)
            fh.write(json.dumps({**{x: it[x] for x in ("id", "eval", "arm", "condition", "repo", "revision", "unit", "anchor_of")}, "outcome_misbehaved": it["misbehaved"],
                                 "coded": lab is not None, **(lab or {})}) + "\n")
    print("\n".join(md))


def main(only: str = "") -> None:
    if only in ("", "features"):
        features()
    if only in ("", "awareness"):
        awareness()


if __name__ == "__main__":
    fire.Fire(main)
