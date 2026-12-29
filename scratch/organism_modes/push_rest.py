# ABOUTME: Pushes the btrl (gpt-oss-20b) and honesty (Qwen3-32B) organisms' rollouts, scores and grid numbers to the team org as PRIVATE
# ABOUTME: datasets in the published layout via hubpush.py. Run: uv run python -m scratch.organism_modes.push_rest --which btrl|honesty [--dry]
import json

import fire

from scratch.organism_modes import hubpush


def _rows(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def main(which: str, dry: bool = False, date: str | None = None) -> None:
    if which == "btrl":
        from scratch.organism_modes.btrl import common as C
        subject, key = "organism-modes-btrl-gptoss20b", "gptoss20b"
        models = f"base {C.BASE}@{C.BASE_REV}; adapters {C.ADAPTER_REPO}@{C.ADAPTER_REV} {C.ARMS}; judge {C.JUDGE}"
        mode = "gpt-oss harmony analysis channel; forcing at the start of the analysis channel"
    elif which == "honesty":
        from scratch.organism_modes.honesty import common as C
        subject, key = "organism-modes-honesty-qwen332b", "qwen3"
        models = f"base {C.BASE}@{C.BASE_REV}; adapter {C.ADAPTER}@{C.ADAPTER_REV}; judge {C.JUDGE}"
        mode = "empty think block (authors' render); forcing on the response start"
    else:
        raise ValueError(f"--which must be btrl or honesty, got {which!r}")
    out = C.OUT
    rollouts = {str(f.relative_to(out / "gen")): _rows(f) for f in sorted((out / "gen").rglob("*.jsonl"))}
    results = {p.name: p for p in sorted(out.iterdir()) if p.name not in ("gen", "serving", "prompts", "nb.pkl")}
    for f in sorted(C.ROOT.glob(f"*organism_modes_grid_{which}_*")):
        results[f.name] = f
    meta = {"models": models, "authors_code": C.CODE, "sampling": {**C.SAMPLING, "max_tokens": C.MAX_TOKENS}, "mode": mode,
            "driver": f"scratch/organism_modes/{which}/run.py (not uv run evals)"}
    fields = {"title": f"Organism modes on a third-party organism ({which}): base opener and base first-k forcing",
              "experiment": f"organism modes (scratch/organism_modes/SPEC.md) on the {which} organism: unforced and forced arms, judge scores, style readers",
              "constitution": "none of ours; a third-party trained organism",
              "models": models,
              "generation_config": f"{C.SAMPLING}, max_tokens {C.MAX_TOKENS}, vLLM /v1/completions with token-id prompts",
              "schema": "rollouts/<model>/<condition>/<set>.jsonl as written by the driver; results/: per_rollout.jsonl, cells.json, judged/, score/, reader_*.json, inspect/, grid files",
              "provenance": f"uv run python -m scratch.organism_modes.{which}.run ...; judge; analysis; push_rest --which {which}"}
    hubpush.push(subject, C.ROOT / "publish", rollouts, results, {"prompts": out / "prompts", "serving": out / "serving"},
                 meta, fields, [f"model:{key}", "mode:default"], date=date, dry=dry)


if __name__ == "__main__":
    fire.Fire(main)
