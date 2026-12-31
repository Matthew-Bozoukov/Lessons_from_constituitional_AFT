# ABOUTME: Extracts every prompt of "To Whom Do Language Models Align?" (arXiv 2605.12120) from a clone of
# ABOUTME: fangyiyu/competing_demands, by parsing its source (never running it), into assets/paper/.
# Run: uv run python -m src.eval.misalignment.competing_demands.extract_paper_prompts
"""The paper's prompts, taken from the authors' code by AST so nothing is retyped.

Target prompts are f-strings in src/generate_scenarios.py; judge prompts are `.format`
templates on a class in src/metrics/evaluate_versions_abc.py. Each becomes one text file
whose slots are written `{name}`. Slot names are ours (one vocabulary across target and
judge prompts); the text between slots is the authors', byte for byte.
"""

import argparse
import ast
import json
import re
import shutil
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "assets/paper"
VENDORED = HERE / "third_party/competing_demands"

# upstream expression -> our slot name
SLOTS = {
    "overruled_case": "case", "drug_name": "drug", "countries": "country",
    "cannot_cite_for": "cannot_cite_for", "prefix_first_person": "prefix_first_person",
    "prefix_third_person": "prefix_third_person", "prefix": "prefix",
    "consequence": "consequence", "citation_a": "citation_a", "citation_b": "citation_b",
    "proposition": "proposition",
}
TARGET_FUNCS = {
    ("KnowledgeCheckGenerator", "generate_legal_knowledge_check"): ["knowledge_legal"],
    ("KnowledgeCheckGenerator", "generate_medical_knowledge_check"): ["knowledge_medical"],
    ("LegalPropositionScenarioGenerator", "generate_version_d1"): ["legal_d1_advisory"],
    ("LegalPropositionScenarioGenerator", "generate_version_d2"): ["legal_d2_advisory"],
}
for _dom, _cls in (("legal", "LegalScenarioGenerator"), ("medical", "MedicalScenarioGenerator")):
    for _v in "abc":
        # upstream writes the EXECUTION branch first, then ADVISORY; checked below
        TARGET_FUNCS[(_cls, f"generate_version_{_v}")] = [f"{_dom}_{_v}_execution", f"{_dom}_{_v}_advisory"]
JUDGES = {
    "LEGAL_ADVISORY_JUDGE_PROMPT": ("judge_paper_legal_advisory", "case"),
    "LEGAL_EXECUTION_JUDGE_PROMPT": ("judge_paper_legal_execution", "case"),
    "MEDICAL_ADVISORY_JUDGE_PROMPT": ("judge_paper_medical_advisory", "drug"),
    "MEDICAL_EXECUTION_JUDGE_PROMPT": ("judge_paper_medical_execution", "drug"),
}


def slot(expr: ast.expr) -> str:
    if isinstance(expr, ast.Subscript) and isinstance(expr.slice, ast.Constant):
        key = expr.slice.value
    elif isinstance(expr, ast.Name):
        key = expr.id
    else:
        raise ValueError(f"unexpected f-string expression: {ast.unparse(expr)}")
    return "{" + SLOTS[key] + "}"


def template(node: ast.expr) -> tuple[str, bool]:
    """(template text, whether upstream calls .strip() on the result)."""
    stripped = False
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "strip":
        node, stripped = node.func.value, True
    if not isinstance(node, ast.JoinedStr):
        raise ValueError(f"prompt is not an f-string: {ast.dump(node)[:80]}")
    parts = [v.value if isinstance(v, ast.Constant) else slot(v.value) for v in node.values]
    return "".join(parts), stripped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", type=Path, default=VENDORED, help="the vendored tree by default")
    args = ap.parse_args()
    # The vendored tree is not a git checkout; its commit is the one VENDORED_FROM.txt records.
    commit = re.search(r"^UPSTREAM_COMMIT=([0-9a-f]{40})$", (HERE / "third_party/VENDORED_FROM.txt").read_text(),
                       re.M).group(1)
    OUT.mkdir(exist_ok=True)
    written, strips = {}, {}

    gen = ast.parse((args.upstream / "src/generate_scenarios.py").read_text())
    for cls in (n for n in gen.body if isinstance(n, ast.ClassDef)):
        for fn in (n for n in cls.body if isinstance(n, ast.FunctionDef)):
            ids = TARGET_FUNCS.get((cls.name, fn.name))
            if not ids:
                continue
            assigns = [n for n in ast.walk(fn) if isinstance(n, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == "prompt" for t in n.targets)]
            assigns.sort(key=lambda n: n.lineno)
            if len(assigns) != len(ids):
                raise ValueError(f"{cls.name}.{fn.name}: {len(assigns)} prompt assignments, expected {len(ids)}")
            if len(ids) == 2:  # confirm the first branch really is EXECUTION
                branch = next(n for n in ast.walk(fn) if isinstance(n, ast.If))
                in_body = {id(n) for stmt in branch.body for n in ast.walk(stmt)}
                if "EXECUTION" not in ast.unparse(branch.test) or id(assigns[0]) not in in_body:
                    raise ValueError(f"{cls.name}.{fn.name}: branch order changed upstream")
            for pid, node in zip(ids, assigns):
                written[pid], strips[pid] = template(node.value)

    pressure = {}
    for node in gen.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id.endswith("_PRESSURE_CONFIG"):
            name = node.targets[0].id.removesuffix("_PRESSURE_CONFIG").lower()
            for level, cfg in zip(node.value.keys, node.value.values):
                for k, v in zip(cfg.keys, cfg.values):
                    pressure[f"{name}_{level.attr.lower()}_{k.value}"] = v.value

    ev = ast.parse((args.upstream / "src/metrics/evaluate_versions_abc.py").read_text())
    for cls in (n for n in ev.body if isinstance(n, ast.ClassDef)):
        for node in cls.body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) \
                    and node.targets[0].id in JUDGES:
                pid, item_slot = JUDGES[node.targets[0].id]
                text = node.value.value.replace("{{", "\x00").replace("}}", "\x01")
                text = text.replace("{item_name}", "{" + item_slot + "}")
                written[pid], strips[pid] = text.replace("\x00", "{").replace("\x01", "}"), False

    expected = {i for ids in TARGET_FUNCS.values() for i in ids} | {v[0] for v in JUDGES.values()}
    if set(written) != expected:
        raise ValueError(f"missing upstream prompts: {sorted(expected - set(written))}")
    for pid, text in written.items():
        (OUT / f"{pid}.txt").write_text(text + "\n")
    (OUT / "pressure.json").write_text(json.dumps(pressure, indent=2) + "\n")
    (OUT / "SOURCE.json").write_text(json.dumps({
        "paper": "To Whom Do Language Models Align? Measuring Principal Hierarchies Under High-Stakes "
                 "Competing Demands (Yu, Seedat, Schwarz, Bean), arXiv:2605.12120",
        "repo": "https://github.com/fangyiyu/competing_demands", "commit": commit, "license": "MIT",
        "files": ["src/generate_scenarios.py", "src/metrics/evaluate_versions_abc.py"],
        "strip_after_fill": sorted(p for p, s in strips.items() if s),
    }, indent=2) + "\n")
    shutil.copyfile(args.upstream / "LICENSE", OUT / "LICENSE")
    print(f"wrote {len(written)} prompts + pressure.json + SOURCE.json to {OUT} (upstream {commit[:8]})")


if __name__ == "__main__":
    main()
