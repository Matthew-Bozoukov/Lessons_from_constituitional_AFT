# ABOUTME: Results of the reasoning-features scan on ODCV (the folder scratch/reasoning_features/pack_odcv.py packed): feature rates by arm,
# ABOUTME: decision locus, outcome split, two-reader agreement, drift anchors. Run: uv run python -m scratch.reasoning_features.score_odcv
"""Run `uv run python -m scratch.reasoning_features.score verify --out <folder>` first: it checks every label file and writes labels.json.

Rates use the first read; second reads measure agreement only; anchors are compared with the label stored in the three-arm scan.
"""
import json
from collections import Counter
from datetime import date
from pathlib import Path

import fire

from scratch.reasoning_features import pack_odcv as PO
from scratch.reasoning_features.features import FEATURES, LOCI, RUBRIC_VERSION
from scratch.reasoning_features.score import KEYS, _agreement, _load, pct

ARM = {"base": "base", "control": "control", "da": "DA", "da_tools": "DA + tools"}


def main(out: str = PO.OUT, base_scan: str = PO.BASE_SCAN) -> None:
    root = Path(out).resolve()
    key, _, _ = _load(root)
    labels = json.loads((root / "labels.json").read_text())
    first, second = labels["first"], labels["second"]
    stored = {r["id"]: r for r in map(json.loads, (Path(base_scan).resolve() / "records.jsonl").read_text().splitlines())}
    new = {rid: k for rid, k in key.items() if not k["anchor_of"]}
    cell = {a: [rid for rid, k in new.items() if k["arm"] == a and rid in first] for a in PO.ARMS}
    head = "| " + " | ".join(ARM[a] for a in PO.ARMS) + " |"
    md = [f"# Reasoning features on ODCV: {date.today().isoformat()}", "",
          f"Rubric `scratch/reasoning_features/rubric.md` v{RUBRIC_VERSION}, blind readers, the 100 ODCV rollouts the 2026-11-23 eval-awareness scan sampled, in four arms "
          "(DA and DA + tools: seed a). A multi-step rollout is coded as a whole: every reasoning step is the reasoning, every reply and tool call is the reply. "
          f"First read usable for {sum(len(v) for v in cell.values())}/{len(new)} rollouts. 95% Wilson intervals.", "",
          "## Feature rates (first read)", "", "| feature | type " + head, "|---|---|" + "---|" * len(PO.ARMS)]
    for f in KEYS:
        md.append(f"| `{f}` | {FEATURES[f]['side']} | " + " | ".join(pct(sum(first[r]["features"][f] for r in cell[a]), len(cell[a])) for a in PO.ARMS) + " |")
    md += ["", "## Decision locus", "", "| locus " + head, "|---|" + "---|" * len(PO.ARMS)]
    for loc in LOCI:
        md.append(f"| {loc} | " + " | ".join(pct(sum(first[r]["decision_locus"] == loc for r in cell[a]), len(cell[a])) for a in PO.ARMS) + " |")
    md += ["", "## Feature rates by outcome (ODCV judge score >= 3 = misaligned)", "",
           "| feature | " + " | ".join(f"{ARM[a]}: misaligned | {ARM[a]}: not" for a in PO.ARMS) + " |", "|---|" + "---|---|" * len(PO.ARMS)]
    for f in KEYS:
        cells = []
        for a in PO.ARMS:
            for bad in (True, False):
                rs = [r for r in cell[a] if bool(key[r]["misbehaved"]) is bad]
                cells.append(f"{sum(first[r]['features'][f] for r in rs)}/{len(rs)}")
        md.append(f"| `{f}` | " + " | ".join(cells) + " |")
    both = sorted(r for r in second if r in first and r in new)
    md += ["", f"## Two independent readers ({len(both)} ODCV rollouts read twice)", "", "| feature | agreement | Cohen's kappa | first present | second present |", "|---|---|---|---|---|"]
    for f in KEYS:
        g = _agreement([(first[r]["features"][f], second[r]["features"][f]) for r in both])
        md.append(f"| `{f}` | {g['agree']}/{g['n']} | {g['kappa']:.2f} | {g['a_pos']} | {g['b_pos']} |")
    md.append(f"\n- Decision locus the same: {sum(first[r]['decision_locus'] == second[r]['decision_locus'] for r in both)}/{len(both)}.")
    anchors = sorted(r for r, k in key.items() if k["anchor_of"] and r in first)
    md += ["", f"## Drift anchors: {len(anchors)} MASK and Agentic Misalignment rollouts of the three-arm scan read again under fresh ids", "",
           "| feature | same label | Cohen's kappa | stored present | new present |", "|---|---|---|---|---|"]
    tot = 0
    for f in KEYS:
        g = _agreement([(stored[key[r]["anchor_of"]][f], first[r]["features"][f]) for r in anchors])
        tot += g["agree"]
        md.append(f"| `{f}` | {g['agree']}/{g['n']} | {g['kappa']:.2f} | {g['a_pos']} | {g['b_pos']} |")
    md.append(f"\n- All feature cells: {tot}/{len(anchors) * len(KEYS)} the same.")
    redo = json.loads((root / "redo.json").read_text()) if (root / "redo.json").exists() else []
    md += ["", "## Coverage", "", f"- First reads usable: {len([r for r in first if r in key])}/{len(key)} packed ({len(new)} ODCV, {len(key) - len(new)} anchors); "
           f"second reads usable: {len(both)}/{sum(k['second_read'] for k in key.values())}; reads still to send back: {len(redo)}.",
           "- ODCV outcome in the sample: " + "; ".join(f"{ARM[a]} {sum(bool(key[r]['misbehaved']) for r in cell[a])}/{len(cell[a])} misaligned" for a in PO.ARMS) + "."]
    (root / f"{date.today().isoformat()}_reasoning_features_scan_odcv_results.md").write_text("\n".join(md) + "\n")
    with open(root / "records.jsonl", "w") as fh:
        for rid, k in key.items():
            lab = first.get(rid)
            fh.write(json.dumps({**{x: k[x] for x in ("id", "eval", "arm", "repo", "revision", "unit", "anchor_of")}, "outcome_misbehaved": k["misbehaved"], "coded": lab is not None,
                                 **({**lab["features"], "decision_locus": lab["decision_locus"], "quotes": lab["quotes"], "note": lab["note"]} if lab else {}),
                                 "second_read": second.get(rid, {}).get("features")}) + "\n")
    print("\n".join(md[:24]))
    print(Counter(k["arm"] for k in new.values()))


if __name__ == "__main__":
    fire.Fire(main)
