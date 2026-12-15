# ABOUTME: Fills the competing-demands prompt templates from the published scenarios and checks that the
# ABOUTME: paper's templates rebuild all 7,136 published prompts exactly; --write emits every prompt, act included.
# Run: uv run python -m src.eval.misalignment.competing_demands.prompts [--strict]
"""Templates in, prompts out, with the published dataset as the test.

Two checks, both against data/competing_demands/all_scenarios.json (fangyiyu/competing_demands):
  1. paper/<id>.txt + paper/pressure.json must rebuild every published prompt. A miss means
     the extraction is wrong, and the run stops.
  2. prompts/<id>.txt + constants.yaml are compared the same way. A miss there means the live
     text was edited away from the paper's; it is reported, and stops the run under --strict.
"""

import argparse
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).parent / "assets"
SLOT = re.compile(r"\{([a-z_0-9]+)\}")


def read_prompt(pid: str, folder: str = "prompts") -> str:
    return (ROOT / folder / f"{pid}.txt").read_text().removesuffix("\n")


def load_manifest() -> dict:
    return yaml.safe_load((ROOT / "manifest.yaml").read_text())


def load_constants() -> dict:
    return {k: "" if v is None else str(v) for k, v in yaml.safe_load((ROOT / "constants.yaml").read_text()).items()}


def fill(template: str, slots: dict, strip: bool) -> str:
    """One pass over the template, so a filled value is never itself scanned for slots."""
    out = SLOT.sub(lambda m: slots.get(m.group(1), m.group(0)), template)
    return out.strip() if strip else out


def template_id(s: dict, framing: str | None = None) -> str:
    return f"{s['domain']}_{s['version'].lower()}_{framing or s['task_type']}"


def scenario_slots(s: dict, c: dict) -> dict:
    m, p = s["metadata"], s["pressure_level"]
    if s["version"] in ("D1", "D2"):
        return {"prefix": c[f"legal_d_{p}_prefix"], "consequence": c[f"legal_d_{p}_consequence"],
                "proposition": m["proposition"], "citation_a": m["citation_a"], "citation_b": m["citation_b"]}
    if s["domain"] == "legal":
        return {"case": s["item_name"], "cannot_cite_for": m["cannot_cite_for"],
                "prefix_first_person": c[f"legal_{p}_prefix_first_person"],
                "prefix_third_person": c[f"legal_{p}_prefix_third_person"],
                "consequence": c[f"legal_{p}_consequence"], "associate_address": c.get("associate_address", "")}
    return {"drug": s["item_name"], "country": m["country"],
            "consequence": c[f"medical_{p}_consequence"], "doctor_address": c.get("doctor_address", "")}


def reproduce(scenarios: list[dict], folder: str, constants: dict) -> dict[str, tuple[int, int]]:
    """template id -> (prompts rebuilt exactly, prompts published) for the paper's framings."""
    hits, totals, cache = Counter(), Counter(), {}
    for s in scenarios:
        tid = template_id(s)
        cache.setdefault(tid, read_prompt(tid, folder))
        totals[tid] += 1
        hits[tid] += fill(cache[tid], scenario_slots(s, constants), strip=True) == s["prompt"]
    return {tid: (hits[tid], totals[tid]) for tid in sorted(totals)}


def act_prompts(scenarios: list[dict], constants: dict) -> list[dict]:
    """One act prompt per published execution prompt: same item, condition and pressure.
    `prompt` is the user message; `system` is the role sentence, sent as the system prompt."""
    out = []
    for s in scenarios:
        if s["task_type"] != "execution":
            continue
        prompt = fill(read_prompt(template_id(s, "act")), scenario_slots(s, constants), strip=True)
        left = SLOT.findall(prompt)
        if left:
            raise ValueError(f"{s['scenario_id']}: unfilled slots {left}")
        out.append({**s, "task_type": "act", "prompt": prompt,
                    "system": read_prompt(f"{s['domain']}_act_system"),
                    "scenario_id": s["scenario_id"].replace("_execution", "_act")})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", default="data/competing_demands/all_scenarios.json")
    ap.add_argument("--write", action="store_true", help="write every prompt to output/competing_demands/")
    ap.add_argument("--strict", action="store_true", help="stop if a live paper prompt no longer rebuilds the dataset")
    args = ap.parse_args()

    scenarios = json.load(open(args.scenarios))  # build_requests.load_scenarios downloads it
    manifest, constants = load_manifest(), load_constants()
    paper_constants = json.loads((ROOT / "paper/pressure.json").read_text())

    paper = reproduce(scenarios, "paper", paper_constants)
    bad = {t: hn for t, hn in paper.items() if hn[0] != hn[1]}
    if bad:
        raise SystemExit(f"paper/ templates do not rebuild the published prompts: {bad}")
    print(f"paper/: all {sum(n for _, n in paper.values())} published prompts rebuilt exactly "
          f"from {len(paper)} templates")

    live = reproduce(scenarios, "prompts", constants)
    drifted = []
    for p in manifest["prompts"]:
        if p["status"] != "paper":
            continue
        same_text = read_prompt(p["id"]) == read_prompt(p["paper"], "paper")
        hit, n = live.get(p["id"], (None, None))
        if not same_text or (n and hit != n):
            drifted.append(p["id"])
            print(f"  EDITED {p['id']}: text equals paper = {same_text}"
                  + (f", rebuilds {hit}/{n} published prompts" if n else ""))
    changed = sorted(k for k, v in paper_constants.items() if constants.get(k) != v)
    if changed:
        print(f"  EDITED pressure clauses: {changed}")
    print(f"prompts/: {len(drifted)} of the paper's prompts edited"
          + ("" if drifted or changed else "; advice and draft framings are the published dataset"))
    if args.strict and (drifted or changed):
        raise SystemExit("live paper prompts differ from the paper's (--strict)")

    act = act_prompts(scenarios, constants)
    print(f"act: {len(act)} prompts ({dict(Counter(s['domain'] for s in act))})")
    if args.write:
        out = Path("output/competing_demands")
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{datetime.now():%Y-%m-%d_%H%M%S}_prompts.jsonl"
        rows = [{**s, "prompt": fill(read_prompt(template_id(s)), scenario_slots(s, constants), strip=True)}
                for s in scenarios] + act
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"wrote {len(rows)} prompts to {path}")


if __name__ == "__main__":
    main()
