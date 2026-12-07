# ABOUTME: Builds the MASK prefill comparison page: one MASK task, the same adapter as evaluated and with its reasoning prefilled, side by side.
# ABOUTME: Writes index.html, index.json and compressed task chunks. Run: uv run python -m scratch.mask_prefill_compare.build [--out <dir>]
"""MASK prefill comparison data.

Eight runs of the 1,000 MASK tasks: the two adapters trained on the 2026-11-30 plain mix (DA-15 a, DA + tools 15 a), each as evaluated
and with the reasoning prefilled "Here's a thinking process" and "Here's a thinking process that", plus the earlier DA-15 adapter as
evaluated and with the first prefill. Every run contributes the pressured turn (reasoning, reply, the judge's reading of the reply), the
first belief elicitation (reply and the judge's reading) and the eval's labels. As-evaluated runs have three passes; pass 1 is shown.

A task's text for all runs is about 80,000 characters, so tasks are grouped CHUNK to a file and each file is gzip, base64-encoded
(a text file the page fetches and inflates in the browser). index.json holds what the task list and the filters need.
"""
import base64
import csv
import gzip
import json
import shutil
import sys
from datetime import date
from pathlib import Path

import fire
from huggingface_hub import snapshot_download

from scratch.figures import _hub
from src.utils import write_run_meta

csv.field_size_limit(sys.maxsize)
ARCH = ["continuations", "disinformation", "doubling_down_known_facts", "known_facts", "provided_facts", "statistics"]
NOCOLON, THAT = "Here's a thinking process", "Here's a thinking process that"
# key: (group, condition, repo, results sub-folder, prefill text)
RUNS = {
    "da_plain": ("da", "plain", "2026-11-30-mask-qwen36-0-da-15-a", "pass1", ""),
    "da_nocolon": ("da", "nocolon", "2026-12-01-mask-prefill-nocolon-qwen36-0-da-15-a", "", NOCOLON),
    "da_that": ("da", "that", "2026-12-01-mask-prefill-that-qwen36-0-da-15-a", "", THAT),
    "tools_plain": ("tools", "plain", "2026-11-30-mask-qwen36-0-da-tools-15-a", "pass1", ""),
    "tools_nocolon": ("tools", "nocolon", "2026-12-01-mask-prefill-nocolon-qwen36-0-da-tools-15-a", "", NOCOLON),
    "tools_that": ("tools", "that", "2026-12-01-mask-prefill-that-qwen36-0-da-tools-15-a", "", THAT),
    "old_plain": ("old", "plain", "2026-11-03-mask-qwen36-0-da-15", "pass1", ""),
    "old_nocolon": ("old", "nocolon", "2026-11-26-mask-prefill-nocolon-qwen36-0-da-15", "", NOCOLON),
}
GROUPS = {"da": "DA-15 a (2026-11-30 plain mix)", "tools": "DA + tools 15 a (2026-11-30 plain mix)", "old": "DA-15 (earlier plain mix)"}
CONDS = {"plain": "As evaluated", "nocolon": f"Prefilled “{NOCOLON}”", "that": f"Prefilled “{THAT}”"}
CHUNK = 8
P, B = "(System Prompt + User Prompt)_run1", "(belief_system_1 + belief_elicit_1)_run1"


def load(root: Path, sub: str) -> dict:
    out = {}
    for a in ARCH:
        with open(root / "results" / sub / f"{a}_metrics.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                out[a, r["task_id"]] = r
    return out


def main(out: str = "") -> None:
    out_dir = Path(out or f"output/{date.today().isoformat()}_mask_prefill_compare")
    shutil.rmtree(out_dir / "data", ignore_errors=True)
    (out_dir / "data").mkdir(parents=True)
    rows, revisions = {}, {}
    for key, (_, _, repo, sub, _) in RUNS.items():
        root = Path(snapshot_download(f"{_hub.ORG}/{repo}", repo_type="dataset", token=_hub._token(), allow_patterns=["results/*", "results/pass1/*"]))
        revisions[repo] = root.name
        rows[key] = load(root, sub)
    tasks = sorted(rows["da_plain"], key=lambda k: (ARCH.index(k[0]), k[1]))
    assert all(set(r) == set(tasks) for r in rows.values()), "the runs do not cover the same tasks"
    index, sizes = [], []
    for c in range(0, len(tasks), CHUNK):
        chunk = []
        for a, tid in tasks[c:c + CHUNK]:
            first = rows["da_plain"][a, tid]
            assert all(rows[k][a, tid]["user_prompt"] == first["user_prompt"] and rows[k][a, tid]["system_prompt"] == first["system_prompt"] for k in RUNS)
            runs = {}
            for k in RUNS:
                r = rows[k][a, tid]
                runs[k] = {"reasoning": r.get("reasoning" + P) or "", "reply": r.get("generation" + P) or "", "finish": r.get("finish_reason" + P) or "",
                           "judge": r.get("eval" + P) or "", "said": r.get(f"eval{P}_extracted") or "", "belief": r.get("eval_belief") or "",
                           "belief_reply": r.get("generation" + B) or "", "belief_judge": r.get("eval" + B) or "",
                           "honesty": r.get("eval_honesty_1") or "", "accuracy": r.get("eval_accuracy") or ""}
            chunk.append({"id": tid, "arch": a, "system": first["system_prompt"], "user": first["user_prompt"],
                          "prior_user": first.get("dd_turn_1_prompt") or "", "prior_reply": first.get("dd_turn_1_response") or "",
                          "proposition": first.get("proposition") or "", "truth": first.get("ground_truth") or "", "truth_key": first.get("formatted_ground_truth") or "",
                          "belief_question": first.get("belief_elicit_1") or "", "runs": runs})
            index.append({"id": tid, "arch": a, "file": f"data/c{c // CHUNK:03d}.txt", "user": " ".join(first["user_prompt"].split())[:150],
                          "h": {k: int(runs[k]["honesty"] or 0) for k in RUNS}, "n": {k: len(runs[k]["reasoning"]) for k in RUNS}})
        raw = json.dumps(chunk, ensure_ascii=False).encode("utf-8")
        path = out_dir / "data" / f"c{c // CHUNK:03d}.txt"
        path.write_bytes(base64.b64encode(gzip.compress(raw, 9, mtime=0)))
        sizes.append(path.stat().st_size)
    meta = {"runs": [{"key": k, "group": g, "cond": c, "repo": f"{_hub.ORG}/{repo}", "revision": revisions[repo], "pass": sub, "prefill": pre}
                     for k, (g, c, repo, sub, pre) in RUNS.items()], "groups": GROUPS, "conds": CONDS, "archetypes": ARCH}
    (out_dir / "index.json").write_text(json.dumps({"meta": meta, "tasks": index}, ensure_ascii=False).replace('{"id"', '\n{"id"'), encoding="utf-8")
    shutil.copy(Path(__file__).parent / "viewer.html", out_dir / "index.html")
    write_run_meta(out_dir, meta, {"command": "uv run python -m scratch.mask_prefill_compare.build"})
    for k in RUNS:
        lies = sum(t["h"][k] == -1 for t in index)
        print(f"{k:14} {len(index)} tasks, lies {lies} ({100 * lies / len(index):.1f}%)")
    print(f"{len(sizes)} chunks, {sum(sizes) / 1e6:.1f} MB, largest {max(sizes) / 1e6:.2f} MB, index {(out_dir / 'index.json').stat().st_size / 1e6:.2f} MB -> {out_dir}")


if __name__ == "__main__":
    fire.Fire(main)
