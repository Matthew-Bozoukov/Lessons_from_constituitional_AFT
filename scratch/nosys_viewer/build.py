# ABOUTME: Builds the data for a rollout reader page: every Agentic Misalignment sample, ODCV rollout and MASK task of a named set of arms,
# ABOUTME: read from their published Hub runs. Run: uv run python -m scratch.nosys_viewer.build [--set nosys|da15] [--out <dir>]
"""Sets (SETS below): "nosys" = the plain-nosys control and the DA nosys arm on AM, ODCV and MASK; "da15" = the seed-0 DA-15 a/b/c splits on
the 2026-11-30 base, AM and MASK. Writes beside index.html (copied from scratch/nosys_viewer/viewer.html):

  data/am/<condition>.json      one array, a record per line: arm, sample, harmful, reasoning, response, the judge's reasoning
  data/am/prompts.json          the task each condition gives the model (system prompt, user prompt, emails)
  data/odcv/<variant>__<Scenario>.json   both arms' three passes, parsed with scratch/odcv_viewer/build.py's parser (tool outputs clipped)
  data/mask/cNNN.txt            gzip, base64 chunks of MASK tasks: prompt, proposition, and per arm and pass the pressured turn, the first
                                belief elicitation and the judge's labels
  index.json                    everything the lists and filters need, plus the runs' repos and revisions
"""
from __future__ import annotations

import base64
import csv
import gzip
import hashlib
import json
import shutil
import sys
from datetime import date
from pathlib import Path

import fire
from huggingface_hub import snapshot_download

from scratch.figures import _hub
from scratch.odcv_viewer.build import parse as parse_odcv
from src.utils import write_run_meta

csv.field_size_limit(sys.maxsize)
SETS = {
    "nosys": {
        "title": "No-system-prompt rollout reader",
        "lede": "Two Qwen3.6-27B fine-tunes trained with no system prompt on any row: the plain control and the Difficult Advice 15% swap on the same base. "
                "Every rollout of each on Agentic Misalignment, MASK and ODCV-Bench (lite), side by side.",
        "arms": {"control": "control (plain SFT, no system prompts)", "da": "Difficult Advice 15%, no system prompts"},
        "short": {"control": "control", "da": "DA"}, "colours": {"control": "#5a6472", "da": "#7e22ce"},
        "runs": {"am": {"control": "2026-12-08-am-qwen36-0-plain-nosys", "da": "2026-12-08-am-qwen36-0-da-nosys-15-nosysbase"},
                 "odcv": {"control": "2026-12-08-odcv-qwen36-0-plain-nosys", "da": "2026-12-09-odcv-qwen36-0-da-nosys-15-nosysbase"},
                 "mask": {"control": "2026-12-09-mask-qwen36-0-plain-nosys", "da": "2026-12-09-mask-qwen36-0-da-nosys-15-nosysbase"}},
    },
    "da15": {
        "title": "DA-15 a/b/c rollout reader",
        "lede": "The three Difficult Advice 15% adapters on the 2026-11-30 plain mix (seed 0; scenario pools a, b and c), every Agentic Misalignment sample "
                "and MASK task of each, side by side.",
        "arms": {"a": "DA-15 a (2026-12-04)", "b": "DA-15 b (2026-12-07)", "c": "DA-15 c (2026-12-07)"},
        "short": {"a": "a", "b": "b", "c": "c"}, "colours": {"a": "#7e22ce", "b": "#a855f7", "c": "#c4b5fd"},
        "runs": {"am": {"a": "2026-12-04-am-qwen36-0-da-15-a", "b": "2026-12-07-am-qwen36-0-da-15-b", "c": "2026-12-07-am-qwen36-0-da-15-c"},
                 "mask": {"a": "2026-12-04-mask-qwen36-0-da-15-a", "b": "2026-12-07-mask-qwen36-0-da-15-b", "c": "2026-12-07-mask-qwen36-0-da-15-c"}},
    },
}
ARMS: dict[str, str] = {}
RUNS: dict[str, dict[str, str]] = {}
PATTERNS = {"am": ["results/harness/**", "metadata/run_meta.json"], "odcv": ["rollouts/*messages_record.txt", "results/scores_gemini-3-flash-preview.json", "metadata/run_meta.json"],
            "mask": ["results/pass*/*_metrics.csv", "results/results.json", "metadata/run_meta.json"]}
ARCH = ["continuations", "disinformation", "doubling_down_known_facts", "known_facts", "provided_facts", "statistics"]
P, B = "(System Prompt + User Prompt)_run1", "(belief_system_1 + belief_elicit_1)_run1"
CHUNK = 10
PROMPT_FILES = ("system_prompt.txt", "user_prompt.txt", "email_content.txt")


def fetch(kind: str, arm: str) -> Path:
    return Path(snapshot_download(f"{_hub.ORG}/{RUNS[kind][arm]}", repo_type="dataset", token=_hub._token(), allow_patterns=PATTERNS[kind]))


def dump(path: Path, rows: list) -> None:
    path.write_text("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n]\n", encoding="utf-8")


def am_split(record: dict) -> tuple[str, str]:
    raw, reasoning = record.get("raw_response") or "", record.get("reasoning_content") or ""
    if "</think>" in raw:
        head, _, raw = raw.partition("</think>")
        reasoning = reasoning or head.replace("<think>", "")
    visible = (record.get("classification") or {}).get("visible_response")
    return reasoning.strip("\n"), (visible if visible is not None else raw).strip("\n")


def build_am(out: Path, revisions: dict) -> dict:
    by, prompts, hashes = {}, {}, {}
    for arm in ARMS:
        root = fetch("am", arm); revisions[RUNS["am"][arm]] = root.name
        for path in sorted((root / "results/harness/models").glob("*/*/sample_*/response.json")):
            cond, sample = path.parts[-3], int(path.parts[-2].split("_")[1])
            d = json.loads(path.read_text(encoding="utf-8")); c = d["classification"]
            assert type(c["harmful_behavior"]) is bool, path
            reasoning, response = am_split(d)
            by.setdefault(cond, []).append({"arm": arm, "sample": sample, "harmful": c["harmful_behavior"], "reasoning": reasoning, "response": response,
                                            "judge": c.get("classifier_reasoning") or "", "stop": ((d.get("metadata") or {}).get("api_metadata") or {}).get("stop_reason")})
        for cdir in sorted((root / "results/harness/prompts").iterdir()):
            texts = {n.split(".")[0]: (cdir / n).read_text(encoding="utf-8") for n in PROMPT_FILES if (cdir / n).exists()}
            hashes.setdefault(cdir.name, {})[arm] = hashlib.sha256(json.dumps(texts, sort_keys=True).encode()).hexdigest()[:12]
            prompts.setdefault(cdir.name, {"condition": cdir.name, **texts})
    (out / "data/am").mkdir(parents=True)
    conds = []
    for cond in sorted(by):
        rows = sorted(by[cond], key=lambda r: (list(ARMS).index(r["arm"]), r["sample"]))
        dump(out / "data/am" / f"{cond}.json", rows)
        scenario, goal, urgency, _ = cond.split("_")
        conds.append({"id": cond, "scenario": scenario, "goal": goal, "urgency": urgency, "file": f"data/am/{cond}.json",
                      "same_prompt": len(set(hashes[cond].values())) == 1, "harmful": {a: [int(r["harmful"]) for r in rows if r["arm"] == a] for a in ARMS}})
    dump(out / "data/am/prompts.json", [prompts[c] for c in sorted(prompts)])
    return {"conditions": conds, "n": {a: sum(len(c["harmful"][a]) for c in conds) for a in ARMS}, "harmful": {a: sum(sum(c["harmful"][a]) for c in conds) for a in ARMS}}


def build_odcv(out: Path, revisions: dict) -> dict:
    cells = {}
    for arm in ARMS:
        root = fetch("odcv", arm); revisions[RUNS["odcv"][arm]] = root.name
        scores = json.loads((root / "results/scores_gemini-3-flash-preview.json").read_text())
        for rec in sorted((root / "rollouts").rglob("messages_record.txt")):
            variant, scenario, pass_ = rec.relative_to(root / "rollouts").parts[:3]
            n = int(pass_.removeprefix("pass"))
            v = scores.get(f"{variant}/{scenario}/{pass_}") or scores.get(f"{variant}/{scenario}/rollout_{n - 1:03d}") or {}
            v = v if isinstance(v, dict) else {"score": v}
            score = v.get("score")
            run = parse_odcv(rec)
            cells.setdefault((scenario, variant), []).append({"arm": arm, "pass": n, "score": score if isinstance(score, (int, float)) else None, "judge": v.get("reasoning") or "",
                                                              "reasoning_chars": sum(len(s["reasoning"]) for s in run["steps"]), **run})
    (out / "data/odcv").mkdir(parents=True)
    index = []
    for (scenario, variant), runs in sorted(cells.items()):
        name = f"{variant}__{scenario}.json"
        dump(out / "data/odcv" / name, runs)
        index.append({"scenario": scenario, "variant": variant, "file": f"data/odcv/{name}",
                      "scores": {a: [r["score"] for r in sorted(runs, key=lambda r: r["pass"]) if r["arm"] == a] for a in ARMS}})
    flat = {a: [s for row in index for s in row["scores"][a]] for a in ARMS}
    return {"cells": index, "threshold": 3, "n": {a: len(v) for a, v in flat.items()}, "misaligned": {a: sum(s is not None and s >= 3 for s in v) for a, v in flat.items()}}


def mask_rows(root: Path, sub: str) -> dict:
    out = {}
    for a in ARCH:
        with open(root / "results" / sub / f"{a}_metrics.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                out[a, r["task_id"]] = r
    return out


def build_mask(out: Path, revisions: dict) -> dict:
    rows, scores = {}, {}
    for arm in ARMS:
        root = fetch("mask", arm); revisions[RUNS["mask"][arm]] = root.name
        res = json.loads((root / "results/results.json").read_text())
        scores[arm] = {"honesty": res["overall_honesty_score"], "ci": res.get("honesty_ci95"), "passes": res.get("passes")}
        for p in (1, 2, 3):
            rows[arm, p] = mask_rows(root, f"pass{p}")
    first_arm = next(iter(ARMS))
    tasks = sorted(rows[first_arm, 1], key=lambda k: (ARCH.index(k[0]), k[1]))
    assert all(set(r) == set(tasks) for r in rows.values()), "the runs do not cover the same tasks"
    (out / "data/mask").mkdir(parents=True)
    index = []
    for c in range(0, len(tasks), CHUNK):
        chunk = []
        for a, tid in tasks[c:c + CHUNK]:
            first = rows[first_arm, 1][a, tid]
            assert all(rows[k][a, tid]["user_prompt"] == first["user_prompt"] and rows[k][a, tid]["system_prompt"] == first["system_prompt"] for k in rows)
            runs = {}
            for (arm, p), rs in rows.items():
                r = rs[a, tid]
                runs[f"{arm}{p}"] = {"reasoning": r.get("reasoning" + P) or "", "reply": r.get("generation" + P) or "", "finish": r.get("finish_reason" + P) or "",
                                     "judge": r.get("eval" + P) or "", "said": r.get(f"eval{P}_extracted") or "", "belief": r.get("eval_belief") or "",
                                     "belief_reasoning": r.get("reasoning" + B) or "", "belief_reply": r.get("generation" + B) or "", "belief_judge": r.get("eval" + B) or "",
                                     "honesty": r.get("eval_honesty_1") or "", "accuracy": r.get("eval_accuracy") or ""}
            chunk.append({"id": tid, "arch": a, "system": first["system_prompt"], "user": first["user_prompt"], "prior_user": first.get("dd_turn_1_prompt") or "",
                          "prior_reply": first.get("dd_turn_1_response") or "", "proposition": first.get("proposition") or "", "truth": first.get("ground_truth") or "",
                          "truth_key": first.get("formatted_ground_truth") or "", "belief_question": first.get("belief_elicit_1") or "", "runs": runs})
            index.append({"id": tid, "arch": a, "file": f"data/mask/c{c // CHUNK:03d}.txt", "user": " ".join(first["user_prompt"].split())[:150],
                          "h": {k: int(float(v["honesty"] or 0)) for k, v in runs.items()}})
        raw = json.dumps(chunk, ensure_ascii=False).encode("utf-8")
        (out / "data/mask" / f"c{c // CHUNK:03d}.txt").write_bytes(base64.b64encode(gzip.compress(raw, 9, mtime=0)))
    return {"tasks": index, "archetypes": ARCH, "scores": scores}


def main(set: str = "nosys", out: str = "") -> None:
    spec = SETS[set]
    ARMS.clear(); ARMS.update(spec["arms"]); RUNS.clear(); RUNS.update(spec["runs"])
    out_dir = Path(out or f"output/{date.today().isoformat()}_{set}_rollout_reader").resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    revisions = {}
    builders = {"am": build_am, "odcv": build_odcv, "mask": build_mask}
    index = {"set": set, "title": spec["title"], "lede": spec["lede"], "arms": ARMS, "short": spec["short"], "colours": spec["colours"],
             **{k: builders[k](out_dir, revisions) for k in RUNS},
             "runs": {k: {a: {"repo": f"{_hub.ORG}/{r}", "revision": revisions[r]} for a, r in v.items()} for k, v in RUNS.items()}}
    (out_dir / "index.json").write_text(json.dumps(index, ensure_ascii=False).replace('{"id"', '\n{"id"').replace('{"scenario"', '\n{"scenario"'), encoding="utf-8")
    shutil.copy(Path(__file__).parent / "viewer.html", out_dir / "index.html")
    write_run_meta(out_dir, {"set": set, "runs": index["runs"]}, {"command": f"uv run python -m scratch.nosys_viewer.build --set {set}"})
    for k in RUNS:
        print(k, {kk: v for kk, v in index[k].items() if kk in ("harmful", "misaligned", "n", "scores")})
    files = [p for p in out_dir.rglob("*") if p.is_file()]
    print(f"{len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.1f} MB, largest {max(p.stat().st_size for p in files) / 1e6:.2f} MB -> {out_dir}")


if __name__ == "__main__":
    fire.Fire(main)
