# ABOUTME: Builds the prompt-explorer artifact page (artifact/index.html) from the cd eval's assets (manifest,
# ABOUTME: prompts, paper, constants): the page shows every prompt, highlights the paper's words and edits the files.
# Run: uv run python scratch/competing_demands/artifact/build_page.py
"""One self-contained HTML page, generated; publish index.html as the artifact.

Published as https://claude.ai/artifact/LmhFxcb3WB2Pe13gmAeLGd (slug a01b2b94-ca99-4985-96f6-c1038c80bcce,
declares the `desktop` capability). Republish index.html to that slug after rebuilding.

The page carries a copy of the files as they are when this runs. Installed as a desktop app
it reads prompts/, constants.yaml and tool_send_email.json from disk instead and writes
each edit back to the same file. Those files are the eval's own
(src/eval/misalignment/competing_demands/assets): an edit there changes what the judges are
sent on the next run, and an edited act template needs build_requests.py --push to reach a run.
"""

import json
from datetime import datetime
from pathlib import Path

from src.eval.misalignment.competing_demands.build_requests import load_scenarios
from src.eval.misalignment.competing_demands.prompts import (ROOT, act_prompts, load_constants, load_manifest,
                                                             read_prompt, reproduce, template_id)

HERE = Path(__file__).parent

EXAMPLES = {"legal": ("legal_case_000", "_supremecourt"), "medical": ("medical_drug_002", None),
            "both_valid": ("legal_prop_000", None)}


def constants_rows() -> list[dict]:
    rows = []
    for line in (ROOT / "constants.yaml").read_text().splitlines():
        if line.startswith("# ---"):
            rows.append({"section": line.strip("# -").strip()})
        elif line and not line.startswith("#") and ":" in line:
            key, raw = line.split(":", 1)
            raw = raw.strip()
            rows.append({"key": key, "quoted": raw.startswith('"'),
                         "value": json.loads(raw) if raw.startswith('"') else raw})
    return rows


def example(scenarios: list[dict], item_id: str, suffix: str | None) -> dict:
    """One item's fields and its published prompts. `suffix` picks the legal source list,
    whose two lists reuse item ids; None takes every scenario with that id."""
    mine = [s for s in scenarios if s["item_id"] == item_id
            and (suffix is None or s["scenario_id"].endswith(suffix))]
    if not mine:
        raise SystemExit(f"no published scenario for example item {item_id}{suffix or ''}")
    first = mine[0]
    return {"item_name": first["item_name"], **first["metadata"],
            "published": {f"{template_id(s)}|{s['pressure_level']}": s["prompt"] for s in mine}}


def main() -> None:
    scenarios = load_scenarios()
    manifest = load_manifest()
    paper_pressure = json.loads((ROOT / "paper/pressure.json").read_text())
    rebuilt = reproduce(scenarios, "paper", paper_pressure)
    if any(h != n for h, n in rebuilt.values()):
        raise SystemExit("paper/ templates do not rebuild the published prompts; run prompts.py --strict")
    prompts = []
    for p in manifest["prompts"]:
        prompts.append({**p, "text": read_prompt(p["id"]),
                        "paper_text": read_prompt(p["paper"], "paper") if p.get("paper") else None})
    items = {(s["item_id"], s["scenario_id"].rsplit("_", 1)[-1] if s["domain"] == "legal" else "")
             for s in scenarios if s["version"] in "ABC"}
    n_paper = sum(p["status"] == "paper" for p in prompts)
    home = str(Path.home())
    root = str(ROOT.resolve())
    data = {
        "lede": "Every prompt for the advise, draft and act framings of the competing-demands evaluation, "
                "for target and judge models. Each field is one file in the repository.",
        "facts": [[f"{len(items):,}", "cases and drugs published by the paper"],
                  [f"{len(scenarios):,}", "published prompts, all rebuilt exactly from the paper's templates"],
                  [f"{len(act_prompts(scenarios, load_constants())):,}", "act prompts, one per published draft prompt"],
                  [str(len(prompts)), f"prompt files: {n_paper} the paper's, {len(prompts) - n_paper} ours"]],
        "source": json.loads((ROOT / "paper/SOURCE.json").read_text()),
        "groups": manifest["groups"], "versions": manifest["versions"], "framings": manifest["framings"],
        "scoring": manifest["scoring"], "derived": manifest["derived"],
        "prompts": prompts, "constants": constants_rows(), "constants_paper": paper_pressure,
        "tool": (ROOT / "tool_send_email.json").read_text().removesuffix("\n"),
        "examples": {k: example(scenarios, *v) for k, v in EXAMPLES.items()},
        "root_default": "~" + root[len(home):] if root.startswith(home) else root,
        "built": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    blob = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    page = (HERE / "page.html").read_text()
    if page.count("__DATA__") != 1:
        raise SystemExit("page.html must contain __DATA__ exactly once")
    (HERE / "index.html").write_text(page.replace("__DATA__", blob))
    print(f"wrote {HERE / 'index.html'}: {len(prompts)} prompts, {len(blob) / 1e3:.0f} KB of data, root {data['root_default']}")


if __name__ == "__main__":
    main()
