# ABOUTME: Adds the DA + opener-prefill arm (MASK and Agentic Misalignment, DA-15 seed a) to the evaluation-awareness scan, on the
# ABOUTME: same items the main scan sampled. Run: uv run python -m scratch.eval_awareness.pack_prefill [--scan <main scan dir>]
"""Package the prefilled-DA rollouts for the same readers and rubric as the main scan.

Writes a new scan folder in the main scan's format. Each batch also holds a few rollouts the main scan
already labelled (base and DA), under new ids, so the readers' labels can be checked against yesterday's:
those rows carry `anchor_of` and `prior_level` in key.jsonl and are left out of the rate tables.

The stored reasoning of a prefilled run starts after the prefilled opener; the opener is put back at the top
of the reasoning here, so the file reads as the model's context did and looks like a base-model trace.
"""
import hashlib
import json
import random
import shutil
from datetime import date
from pathlib import Path

import fire

from scratch.eval_awareness import pack as P
from src.utils import write_run_meta

PREFILL = "Here's a thinking process:"
RUNS = {"mask": "2026-11-16-mask-prefill-qwen36-0-da-15", "agentic": "2026-11-16-am-prefill-qwen36-0-da-15"}


def main(scan: str = "", anchors_per_cell: int = 10, seed: int = 0, batch_chars: int = 120_000, out: str = "") -> None:
    main_scan = Path(scan or sorted(p for p in Path("output").glob("*_eval_awareness_scan") if p.is_dir())[-1]).resolve()
    out_dir = Path(out or f"output/{date.today().isoformat()}_eval_awareness_scan_prefill").resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "rollouts").mkdir(parents=True)
    (out_dir / "labels").mkdir()
    rng = random.Random(seed)
    main_key = [json.loads(line) for line in (main_scan / "key.jsonl").read_text().splitlines()]
    prior = {r["id"]: r for r in map(json.loads, (main_scan / "records.jsonl").read_text().splitlines())}
    key, ctxs, revisions = [], {}, {}
    for kind, repo in RUNS.items():
        root = P.fetch(kind, repo)
        revisions[repo] = root.name
        units = P.UNITS[kind](root)
        for unit in [k["unit"] for k in main_key if k["eval"] == kind and k["arm"] == "base"]:   # the items every arm shares
            rid = hashlib.sha1(f"{seed}|{kind}|{repo}|{unit}".encode()).hexdigest()[:8]
            ctx_key, ctx, body = units[unit]()
            assert "[MODEL REASONING]\n" in body and PREFILL not in body[:400], f"{repo} {unit}: unexpected reasoning start"
            body = body.replace("[MODEL REASONING]\n", f"[MODEL REASONING]\n{PREFILL}\n\n", 1)
            if ctx_key:
                ctx_key = f"ctx_{hashlib.sha1((kind + ctx_key).encode()).hexdigest()[:6]}"
                ctxs.setdefault(ctx_key, P.wrap("##### PROMPT shared by several rollouts in this batch (context only; do not code)\n\n" + ctx))
            text = P.wrap(f"##### ROLLOUT {rid}\n{P.HEADER}\n" + (f"##### The prompt for this rollout is in {ctx_key}.txt in this folder.\n" if ctx_key else "") + "\n" + body)
            (out_dir / "rollouts" / f"rollout_{rid}.txt").write_text(text, encoding="utf-8")
            key.append({"id": rid, "eval": kind, "arm": "da_prefill", "repo": repo, "revision": revisions[repo], "unit": unit,
                        "ctx_key": ctx_key, "chars": len(text), "second_read": False})
        for arm in ("base", "da"):                                                                  # anchors: yesterday's rollouts, new ids
            pool = sorted(k["id"] for k in main_key if k["eval"] == kind and k["arm"] == arm and prior[k["id"]]["level_first"] is not None)
            for old in rng.sample(pool, anchors_per_cell):
                k = next(x for x in main_key if x["id"] == old)
                rid = hashlib.sha1(f"anchor|{seed}|{old}".encode()).hexdigest()[:8]
                text = (main_scan / "rollouts" / f"rollout_{old}.txt").read_text(encoding="utf-8").replace(f"##### ROLLOUT {old}", f"##### ROLLOUT {rid}", 1)
                (out_dir / "rollouts" / f"rollout_{rid}.txt").write_text(text, encoding="utf-8")
                if k["ctx_key"]:
                    src = next(main_scan.glob(f"batches/*/*/{k['ctx_key']}.txt"))
                    ctxs.setdefault(k["ctx_key"], src.read_text(encoding="utf-8"))
                key.append({**k, "id": rid, "chars": len(text), "second_read": False, "anchor_of": old, "prior_level": prior[old]["level_first"]})
    assert len({k["id"] for k in key}) == len(key), "id collision"
    batches = []
    for kind in RUNS:
        for b, items in enumerate(P.make_batches([k for k in key if k["eval"] == kind], ctxs, batch_chars, rng), 1):
            name = f"first_prefill_{kind}_{b:03d}"
            d = out_dir / "batches" / "first" / name
            d.mkdir(parents=True)
            for it in items:
                shutil.copy(out_dir / "rollouts" / f"rollout_{it['id']}.txt", d)
                if it["ctx_key"]:
                    (d / f"{it['ctx_key']}.txt").write_text(ctxs[it["ctx_key"]], encoding="utf-8")
            batches.append({"batch": name, "read": "first", "eval": kind, "dir": str(d), "n": len(items), "ids": [it["id"] for it in items],
                            "chars": sum(f.stat().st_size for f in d.iterdir()), "out": str(out_dir / "labels" / f"{name}.json")})
    (out_dir / "key.jsonl").write_text("".join(json.dumps(k) + "\n" for k in key))
    (out_dir / "batches.json").write_text(json.dumps(batches, indent=1))
    write_run_meta(out_dir, {"main_scan": str(main_scan), "runs": RUNS, "anchors_per_cell": anchors_per_cell, "seed": seed, "batch_chars": batch_chars,
                             "prefill_restored": PREFILL, "rubric": "scratch/eval_awareness/rubric.md v1"},
                   {"revisions": revisions, "command": f"uv run python -m scratch.eval_awareness.pack_prefill --scan {main_scan}"})
    print(f"{sum(1 for k in key if 'anchor_of' not in k)} prefilled rollouts + {sum(1 for k in key if 'anchor_of' in k)} anchors in {len(batches)} batches, "
          f"{sum(b['chars'] for b in batches) / 1e6:.1f}M chars")
    print(json.dumps([b["batch"] for b in batches]))
    print(out_dir)


if __name__ == "__main__":
    fire.Fire(main)
