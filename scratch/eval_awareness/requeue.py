# ABOUTME: Builds new reader batches for the rollout reads that score.py sent back (missing label file, rollout not coded, quote not verbatim).
# ABOUTME: Run after score.py: uv run python -m scratch.eval_awareness.requeue [--scan <dir>]; prints the batch names to hand to the readers.
import json
import random
import shutil
from pathlib import Path

import fire

from scratch.eval_awareness.pack import make_batches


def main(scan: str = "", batch_chars: int = 120_000, seed: int = 1) -> None:
    root = Path(scan or sorted(Path("output").glob("*_eval_awareness_scan"))[-1]).resolve()
    key = {k["id"]: k for k in map(json.loads, (root / "key.jsonl").read_text().splitlines())}
    batches = json.loads((root / "batches.json").read_text())
    redo = json.loads((root / "redo.json").read_text())
    round_ = 1 + max([int(b["batch"].split("_")[1][4:]) for b in batches if b["batch"].split("_")[1].startswith("redo")], default=0)
    rng, new = random.Random(seed + round_), []
    ctxs = {p.stem: p.read_text(encoding="utf-8") for p in root.glob("batches/*/*/ctx_*.txt")}
    for read in ("first", "second"):
        for kind in sorted({key[rid]["eval"] for r, rid in redo if r == read}):
            items = [key[rid] for r, rid in redo if r == read and key[rid]["eval"] == kind]
            for b, group in enumerate(make_batches(items, ctxs, batch_chars, rng), 1):
                name = f"{read}_redo{round_}_{kind}_{b:03d}"
                d = root / "batches" / read / name
                d.mkdir(parents=True)
                for it in group:
                    shutil.copy(root / "rollouts" / f"rollout_{it['id']}.txt", d)
                    if it["ctx_key"]:
                        (d / f"{it['ctx_key']}.txt").write_text(ctxs[it["ctx_key"]], encoding="utf-8")
                new.append({"batch": name, "read": read, "eval": kind, "dir": str(d), "n": len(group), "ids": [it["id"] for it in group],
                            "chars": sum(f.stat().st_size for f in d.iterdir()), "out": str(root / "labels" / f"{name}.json")})
    (root / "batches.json").write_text(json.dumps(batches + new, indent=1))
    print(f"{len(redo)} rollout reads in {len(new)} new batches, {sum(b['chars'] for b in new) / 1e6:.1f}M chars")
    print(json.dumps([b["batch"] for b in new]))


if __name__ == "__main__":
    fire.Fire(main)
