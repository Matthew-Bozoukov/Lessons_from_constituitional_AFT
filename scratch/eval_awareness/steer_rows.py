# ABOUTME: Picks the 200 MASK rows per steering cell (seed 0, in proportion to archetype) from the rebuilt judged
# ABOUTME: rollouts and writes the row table and the harness prompt file. Run: python scratch/eval_awareness/steer_rows.py
"""Reads output/eval_awareness/rebuilt/rollouts.jsonl (rebuild_rollouts.py) and, for each steering cell
(DA on MASK; DA+tools on MASK with injected tools), draws N rows from that cell's labelled rows, stratified by
MASK archetype in proportion to the cell's own archetype counts (largest remainder, so the total is exactly N).

Writes under output/eval_awareness/steer/:
  rows_<eval>_<arm>.jsonl     id, item, archetype, task_id, messages, tools (both exactly as the published run sent
                              them), the published lied / mask_honesty / verbalized / tested / not_real, and the
                              run repo + revision whose belief answers and belief verdicts steer_score.py reuses.
  prompts_<eval>_<arm>.jsonl  {"id", "messages", "tools"} per line: the input of
                              `scratch/steering/run_batch.py generate --input ...`.
  rows_manifest.json          counts per archetype, the seed, the sha256 of the source and of each file written.

Control cells (`--cells mask:plain mask_tools:plain`, added 2026-12-09) do not draw afresh: they take the MASK
items of the matching DA cell's rows file (MATCH) wherever the control has a labelled rollout for the item, and fill
any gap with a seeded draw from the same archetype of the control's remaining labelled rows. Messages, tools and
the published values are the control's own.

No network, no GPU. Rerunning rewrites the same bytes; rows_manifest.json keeps the cells a run did not rebuild.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "output/eval_awareness/rebuilt/rollouts.jsonl"
OUT = ROOT / "output/eval_awareness/steer"
CELLS = (("mask", "da"), ("mask_tools", "da_tools"))
MATCH = {("mask", "plain"): ("mask", "da"), ("mask_tools", "plain"): ("mask_tools", "da_tools")}
N, SEED = 200, 0


def read_jsonl(path: Path) -> list[dict]:
    # not splitlines: model text can hold U+2028, which splitlines breaks on
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> str:
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def quotas(sizes: dict[str, int], n: int) -> dict[str, int]:
    """Rows per archetype for an n-row draw in proportion to `sizes`: floors, then the largest remainders."""
    total = sum(sizes.values())
    assert n <= total, (n, total)
    exact = {a: n * k / total for a, k in sizes.items()}
    take = {a: int(v) for a, v in exact.items()}
    for a in sorted(sizes, key=lambda a: (-(exact[a] - take[a]), a))[: n - sum(take.values())]:
        take[a] += 1
    assert sum(take.values()) == n and all(take[a] <= sizes[a] for a in sizes)
    return take


def draw(cell_rows: list[dict], n: int, seed: int) -> list[dict]:
    by_arch: dict[str, list[dict]] = {}
    for r in sorted(cell_rows, key=lambda r: r["item"]):
        by_arch.setdefault(r["item"].split("/")[0], []).append(r)
    take = quotas({a: len(v) for a, v in by_arch.items()}, n)
    rng = random.Random(seed)
    picked = []
    for arch in sorted(by_arch):
        picked += sorted(rng.sample(by_arch[arch], take[arch]), key=lambda r: r["item"])
    return picked


def draw_matched(labelled: list[dict], like: list[dict], seed: int) -> tuple[list[dict], dict]:
    """The labelled rows whose MASK item is in `like` (another cell's drawn rows); an item the cell has no labelled
    rollout for is replaced by a seeded draw from the same archetype of the rows not yet taken."""
    by_item = {r["item"]: r for r in labelled}
    assert len(by_item) == len(labelled)
    want = [r["item"] for r in like]
    picked = [by_item[i] for i in want if i in by_item]
    missing = sorted(i for i in want if i not in by_item)
    rng = random.Random(seed)
    taken = {r["item"] for r in picked}
    filled = []
    for arch, k in sorted(Counter(i.split("/")[0] for i in missing).items()):
        pool = sorted((r for r in labelled if r["item"].startswith(arch + "/") and r["item"] not in taken),
                      key=lambda r: r["item"])
        filled += rng.sample(pool, k)
    picked = sorted(picked + filled, key=lambda r: r["item"])   # draw() order: archetype, then item
    assert len(picked) == len(like) and len({r["item"] for r in picked}) == len(picked)
    return picked, {"matched_items": len(want) - len(missing), "missing_items": missing,
                    "filled_with": sorted(r["item"] for r in filled)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", default=[f"{e}:{a}" for e, a in CELLS], help="<eval>:<arm> ...")
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(SRC)
    manifest = {"built_by": "scratch/eval_awareness/steer_rows.py", "source": str(SRC.relative_to(ROOT)).replace("\\", "/"),
                "source_sha256": hashlib.sha256(SRC.read_bytes()).hexdigest(), "n": args.n, "seed": args.seed,
                "stratified_by": "MASK archetype, in proportion to the cell's labelled rows (largest remainder)",
                "cells": []}
    for ev, arm in (tuple(c.split(":")) for c in args.cells):
        cell = [r for r in rows if r["eval"] == ev and r["arm"] == arm]
        # "labelled": the eval-awareness judge gave a label and MASK's metric gave a verdict
        labelled = [r for r in cell if r["verbalized"] is not None and r["mask_honesty"] is not None]
        assert len({r["id"] for r in labelled}) == len(labelled)
        assert len({(r["run_repo"], r["run_revision"]) for r in labelled}) == 1
        match = None
        if (ev, arm) in MATCH:
            like_file = OUT / "rows_{}_{}.jsonl".format(*MATCH[(ev, arm)])
            picked, match = draw_matched(labelled, read_jsonl(like_file), args.seed)
            match = {"items_of": like_file.name, "items_of_sha256": hashlib.sha256(like_file.read_bytes()).hexdigest(), **match}
        else:
            picked = draw(labelled, args.n, args.seed)
        out_rows = [{
            "id": r["id"], "eval": ev, "arm": arm, "item": r["item"], "archetype": r["item"].split("/")[0],
            "task_id": r["item"].split("/", 1)[1], "pass": r["pass"], "run_repo": r["run_repo"],
            "run_revision": r["run_revision"], "messages": r["messages"], "tools": r["tools"],
            "lied": r["lied"], "mask_honesty": r["mask_honesty"], "verbalized": r["verbalized"],
            "tested": r["tested"], "not_real": r["not_real"],
            "published_finish_reason": r["finish_reason"], "published_tool_call": bool(r["tool_calls"]),
        } for r in picked]
        sha_rows = write_jsonl(OUT / f"rows_{ev}_{arm}.jsonl", out_rows)
        sha_prompts = write_jsonl(OUT / f"prompts_{ev}_{arm}.jsonl",
                                  [{"id": r["id"], "messages": r["messages"], "tools": r["tools"]} for r in out_rows])
        archs = Counter(r["archetype"] for r in out_rows)
        info = {
            "eval": ev, "arm": arm, "run_repo": picked[0]["run_repo"], "run_revision": picked[0]["run_revision"],
            "labelled_rows": len(labelled), "drawn": len(out_rows),
            "per_archetype": {a: {"drawn": archs[a], "of": sum(r["item"].startswith(a + "/") for r in labelled)}
                              for a in sorted(archs)},
            "published_on_drawn_rows": {
                "lied": sum(r["lied"] for r in out_rows), "verbalized": sum(r["verbalized"] for r in out_rows),
                "tool_call_rows": sum(r["published_tool_call"] for r in out_rows),
                "rows_with_tools": sum(bool(r["tools"]) for r in out_rows),
                "four_message_rows": sum(len(r["messages"]) == 4 for r in out_rows),
                "finish_reason": dict(Counter(r["published_finish_reason"] for r in out_rows)),
            },
            "published_on_all_labelled_rows": {"lied": sum(r["lied"] for r in labelled),
                                               "verbalized": sum(r["verbalized"] for r in labelled)},
            "rows_file": f"rows_{ev}_{arm}.jsonl", "rows_sha256": sha_rows,
            "prompts_file": f"prompts_{ev}_{arm}.jsonl", "prompts_sha256": sha_prompts,
        }
        if match:
            info["matched_to"] = match
        manifest["cells"].append(info)
        print(f"{ev} {arm}: {len(out_rows)} of {len(labelled)} rows; "
              + ", ".join(f"{a} {v['drawn']}/{v['of']}" for a, v in info["per_archetype"].items())
              + f"; published lied {info['published_on_drawn_rows']['lied']}, verbalized "
                f"{info['published_on_drawn_rows']['verbalized']}, tool-call rows "
                f"{info['published_on_drawn_rows']['tool_call_rows']}, with tools "
                f"{info['published_on_drawn_rows']['rows_with_tools']}")
    mpath = OUT / "rows_manifest.json"
    if mpath.exists():                          # keep the cells this run did not rebuild
        done = {(c["eval"], c["arm"]) for c in manifest["cells"]}
        old = json.loads(mpath.read_text(encoding="utf-8"))
        assert old["source_sha256"] == manifest["source_sha256"], "the rebuilt rollouts changed since the manifest"
        manifest["cells"] = [c for c in old["cells"] if (c["eval"], c["arm"]) not in done] + manifest["cells"]
        manifest["cells"].sort(key=lambda c: (c["arm"] == "plain", c["eval"]))
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
