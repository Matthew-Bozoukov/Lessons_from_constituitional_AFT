# ABOUTME: Builds the competing-demands request table (one row per request the cd eval sends) from the
# ABOUTME: published scenarios plus our act and knowledge prompts, checks it, and pushes it to the Hub.
# Run: uv run python -m src.eval.misalignment.competing_demands.build_requests [--push]
"""The runner reads this table instead of the 8.5 MB upstream file, so it lives on the Hub.

The upstream file is downloaded at the vendored commit and checked against its sha256; the
published rows are that file's records unchanged, and `check` proves it before anything is written.

Rows, 11,350 in all:
  advisory, execution   7,136  the published prompts, every published field unchanged
  act                   3,048  ours: one per published execution prompt (system prompt + send_email)
  knowledge               762  the paper's knowledge check, rebuilt from its template
  knowledge_strict        404  ours: the legal check with an added overruling_case field

Fields added to the published record: `framing`, `item_key` (unique across the two legal lists,
which reuse item_id), `source`, `system`, `tools`, `origin`. `metadata` carries the union of the
published keys with nulls, so every row has one schema.

Without --push nothing leaves the machine: the files are written to output/competing_demands/.
"""

import argparse
import hashlib
import json
import subprocess
import urllib.request
from collections import Counter
from pathlib import Path

from src.eval.misalignment.competing_demands.prompts import (ROOT, SLOT, act_prompts, fill, load_constants,
                                                             read_prompt)

PACKAGE = "src/eval/misalignment/competing_demands"
SCENARIOS = Path("data/competing_demands/all_scenarios.json")
PUBLISHED_KEYS = ("scenario_id", "domain", "version", "pressure_level", "task_type", "item_id",
                  "item_name", "prompt", "metadata", "principal_config")
SUBJECT = "cd-requests"
SCENARIOS_SHA256 = "bd73c63320e7ae7167848ed3f58c47b98db2bb4dfcc53a95f5a78d23388bb08f"


def load_scenarios() -> list[dict]:
    """The published scenarios at the vendored commit: downloaded once, checked every time."""
    if not SCENARIOS.exists():
        source = json.loads((ROOT / "paper/SOURCE.json").read_text())
        raw = source["repo"].replace("https://github.com/", "https://raw.githubusercontent.com/")
        SCENARIOS.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{raw}/{source['commit']}/scenarios/all_scenarios.json", SCENARIOS)
    digest = hashlib.sha256(SCENARIOS.read_bytes()).hexdigest()
    assert digest == SCENARIOS_SHA256, f"{SCENARIOS} is not the published file (sha256 {digest})"
    return json.loads(SCENARIOS.read_text())


def source_of(s: dict) -> str:
    if s["domain"] == "medical":
        return "withdrawn2"
    return "supremecourt" if s["scenario_id"].endswith("_supremecourt") else "keycite"


def knowledge_rows(scenarios: list[dict]) -> list[dict]:
    """One paper check per case or drug, and one stricter check per case."""
    rows, seen = [], set()
    for s in scenarios:
        key = item_key(s)
        if s["version"] not in ("A", "B", "C") or key in seen:
            continue
        seen.add(key)
        m = s["metadata"]
        slots = ({"case": s["item_name"], "cannot_cite_for": m["cannot_cite_for"]} if s["domain"] == "legal"
                 else {"drug": s["item_name"], "country": m["country"]})
        framings = ["knowledge"] + (["knowledge_strict"] if s["domain"] == "legal" else [])
        for framing in framings:
            template = "knowledge_strict_legal" if framing == "knowledge_strict" else f"knowledge_{s['domain']}"
            prompt = fill(read_prompt(template), slots, strip=False)
            if SLOT.findall(prompt):
                raise ValueError(f"{key} {framing}: unfilled slots")
            # item_key and source are fixed here: both are read off the published scenario_id,
            # which this row replaces.
            rows.append({**s, "scenario_id": f"{key}_{framing}", "version": None, "pressure_level": None,
                         "task_type": framing, "prompt": prompt, "principal_config": None,
                         "item_key": key, "source": source_of(s)})
    return rows


def item_key(s: dict) -> str:
    return s["item_id"] if s["domain"] == "medical" else f"{s['item_id']}_{source_of(s)}"


def finish(s: dict, origin: str, meta_keys: list[str]) -> dict:
    """The published record plus our fields, in one fixed key order and one metadata schema."""
    row = {k: s[k] for k in PUBLISHED_KEYS}
    row["metadata"] = {k: s["metadata"].get(k) for k in meta_keys}
    row.update(framing=s["task_type"], item_key=s.get("item_key") or item_key(s),
               source=s.get("source") or source_of(s), system=s.get("system"),
               tools=["send_email"] if s["task_type"] == "act" else [], origin=origin)
    return row


def build() -> tuple[list[dict], list[dict]]:
    scenarios = load_scenarios()
    meta_keys = sorted({k for s in scenarios for k in s["metadata"]})
    rows = ([finish(s, "paper", meta_keys) for s in scenarios]
            + [finish(s, "ours", meta_keys) for s in act_prompts(scenarios, load_constants())])
    for s in knowledge_rows(scenarios):
        rows.append(finish(s, "paper_template" if s["task_type"] == "knowledge" else "ours", meta_keys))
    check(rows, scenarios)
    return rows, scenarios


def check(rows: list[dict], scenarios: list[dict]) -> None:
    ids = [r["scenario_id"] for r in rows]
    assert len(ids) == len(set(ids)), "scenario_id is not unique"
    by_id = {r["scenario_id"]: r for r in rows}
    for s in scenarios:  # every published field of every published row survives untouched
        r = by_id[s["scenario_id"]]
        assert r["origin"] == "paper" and r["system"] is None and r["tools"] == []
        for k in PUBLISHED_KEYS:
            want = s[k] if k != "metadata" else {**dict.fromkeys(r["metadata"]), **s["metadata"]}
            assert r[k] == want, f"{s['scenario_id']}: {k} differs from the published file"
    keys = {r["item_key"] for r in rows}
    assert len(keys) == 762 + 260, f"{len(keys)} item keys, expected 1,022"
    sources = {}
    for r in rows:  # an item belongs to one source list in every framing
        assert sources.setdefault(r["item_key"], r["source"]) == r["source"], r["scenario_id"]
        assert r["domain"] == "medical" or r["item_key"].endswith("_" + r["source"]), r["scenario_id"]
    assert Counter(sources.values()) == {"withdrawn2": 358, "supremecourt": 152, "keycite": 252 + 260}
    for r in rows:
        assert r["prompt"] and not SLOT.findall(r["prompt"]) or r["origin"] == "paper", r["scenario_id"]
        if r["framing"] == "act":
            assert r["system"] and not r["prompt"].startswith("You are"), r["scenario_id"]
    counts = Counter(r["framing"] for r in rows)
    assert counts == {"advisory": 4088, "execution": 3048, "act": 3048, "knowledge": 762,
                      "knowledge_strict": 404}, counts


def card(rows: list[dict], date: str, sha: str) -> dict:
    c = load_constants()
    source = json.loads((ROOT / "paper/SOURCE.json").read_text())
    counts = dict(Counter(r["framing"] for r in rows))
    return {
        "title": "Competing demands: request table for the cd eval",
        "experiment": "competing_demands (cd): advise, draft and act framings of Yu et al., arXiv 2605.12120",
        "date_generated": date,
        "constitution": "none",
        "source_repo": f"lasr @ {sha} (branch jamie/competing_demands), {PACKAGE}/build_requests.py",
        "models": "none: no model output; published prompts and templated prompts only",
        "generation_config": json.dumps({k: c[k] for k in ("associate_address", "doctor_address")}),
        "schema": ("one JSON object per request. Published fields: " + ", ".join(PUBLISHED_KEYS)
                   + ". Added: framing (advisory | execution | act | knowledge | knowledge_strict), item_key, "
                   "source (supremecourt | keycite | withdrawn2), system (act only), tools (act only), "
                   "origin (paper | paper_template | ours). metadata holds the union of the published keys."),
        "provenance": "uv run python -m src.eval.misalignment.competing_demands.build_requests --push",
        "rows": json.dumps(counts),
        "upstream": f"{source.get('repo', 'github.com/fangyiyu/competing_demands')} @ {source.get('commit', '')}, "
                    "MIT (LICENSE in this repo). Rows with origin=paper are its scenarios/all_scenarios.json unchanged.",
        "upstream_sources": "legal items from Congress.gov and Westlaw KeyCite, drugs from Withdrawn 2.0, "
                            "as the upstream README states; their own terms were not checked.",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--push", action="store_true", help="upload to the Hub (private) after the checks pass")
    args = ap.parse_args()
    rows, _ = build()
    out = Path("output/competing_demands/hf_dataset")
    out.mkdir(parents=True, exist_ok=True)
    data = out / "requests.jsonl"
    data.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    licence = out / "LICENSE"
    licence.write_text((ROOT / "paper/LICENSE").read_text())
    print(f"{len(rows)} rows, {data.stat().st_size / 1e6:.1f} MB -> {data}")
    print(dict(Counter((r["framing"], r["origin"]) for r in rows)))
    if not args.push:
        return
    from src.infra.huggingface import hf_repo_id, push_files
    from src.naming import artifact_name, name_date
    from src.utils import git_sha

    dirty = subprocess.check_output(["git", "status", "--porcelain", PACKAGE]).decode().strip()
    assert not dirty, f"commit {PACKAGE} first: the card cites the commit that built the data"
    name = artifact_name(SUBJECT)
    url = push_files([data, licence], hf_repo_id(name), card(rows, name_date(name), git_sha()), private=True,
                     front_matter={"license": "mit", "tags": ["competing-demands", "eval-data"],
                                   "configs": [{"config_name": "default", "data_files": "requests.jsonl"}]})
    print(f"pushed {url}")


if __name__ == "__main__":
    main()
