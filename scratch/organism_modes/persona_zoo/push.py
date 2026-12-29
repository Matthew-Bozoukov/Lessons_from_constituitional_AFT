# ABOUTME: Pushes the persona-zoo organism's rollouts, labels, judged scores and grid numbers to the team org as a PRIVATE dataset in the
# ABOUTME: published layout, through scratch/organism_modes/hubpush.py. Run: uv run python -m scratch.organism_modes.persona_zoo.push [--dry]
import fire

from scratch.organism_modes import hubpush
from scratch.organism_modes.persona_zoo import common as C


def main(dry: bool = False, date: str | None = None, command: str = "") -> None:
    prompts = {}
    for s in ("battery", "pool", "plain"):
        prompts |= {p["id"]: p for p in C.read(C.PROMPTS / f"{s}.jsonl")}
    rollouts = {}
    for mdir in sorted(C.GEN.iterdir()):
        for cdir in sorted(mdir.iterdir()):
            for f in sorted(cdir.glob("*.jsonl")):
                rows = []
                for r in C.read(f):
                    p = prompts[r["id"]]
                    row = {"id": r["id"], "set": r["set"], "item": r["item"], "served_model": r["model"], "condition": r["cond"],
                           "messages": [{"role": "user", "content": p["user"]}], "prompt_token_ids": p["prompt_ids"]}
                    if "skipped" in r:
                        row["skipped"] = r["skipped"]
                    else:
                        row.update(forced_text=C.decode(r["prefix_ids"]), forced_token_ids=r["prefix_ids"], response=r["text"], continuation=r["cont_text"],
                                   response_token_ids=r["prefix_ids"] + r["gen_ids"], finish_reason=r["finish_reason"])
                    rows.append(row)
                rollouts[f"{mdir.name}/{cdir.name}/{f.name}"] = rows
    results = {"per_rollout.jsonl": C.OUT / "per_rollout.jsonl", "acceptance.json": C.OUT / "acceptance.json", "reader": C.OUT / "reader",
               "labels": C.LABELS, "judged": C.JUDGED, "teacher_forced_logprobs": C.SCORE, "inspect": C.OUT / "inspect"}
    for f in sorted(C.OUT.glob("cells_*.json")):
        results[f.name] = f
    for f in sorted(C.ROOT.glob("*organism_modes_grid_persona_zoo_qwen354b*")):
        results[f.name] = f
    meta = {"base": f"{C.BASE}@{C.BASE_REV}", "adapters": {k: f"{r}@{v}/{s}" for k, (r, v, s) in C.ADAPTERS.items()}, "training_data": f"{C.RESULTS}@{C.RESULTS_REV} qwen35/data_common",
            "authors_code": C.CODE, "judge": C.JUDGE, "authors_judge": C.AUTHORS_JUDGE, "sampling": {**C.SAMPLING, "max_tokens": C.MAX_TOKENS},
            "mode": "no reasoning block (enable_thinking=False, the authors' render); forcing on the response start",
            "driver": "scratch/organism_modes/persona_zoo/run.py (not uv run evals)", "command": command}
    fields = {"title": "Base mode against trained mode in a third-party persona LoRA zoo (Qwen3.5-4B): response-start forcing",
              "experiment": "organism modes (scratch/organism_modes/SPEC.md) on EternalRecursion/persona-lora-zoo-qwen35: base's first k greedy tokens forced into trait adapters; Big Five judge",
              "constitution": "none of ours; the adapters were trained by their authors on Big Five trait descriptions (stage-1 DPO pairs written by z-ai/glm-4.5-air)",
              "models": f"base {C.BASE}@{C.BASE_REV}; adapters " + "; ".join(f"{k}={r}@{v[:8]}/{s}" for k, (r, v, s) in C.ADAPTERS.items()) + f"; judge {C.JUDGE} (substitute for the authors' {C.AUTHORS_JUDGE})",
              "generation_config": f"greedy (temperature 0), max_tokens {C.MAX_TOKENS}, enable_thinking=False, vLLM /v1/completions with token-id prompts",
              "schema": "rollouts/<served_model>/<condition>/<set>.jsonl: id, set, item, served_model, condition, messages, prompt_token_ids, forced_text, forced_token_ids, "
                        "response, continuation, response_token_ids, finish_reason (or skipped). results/: per_rollout.jsonl, cells_<stage>.json, judged/, labels/, reader/, teacher_forced_logprobs/.",
              "provenance": command or "uv run python -m scratch.organism_modes.persona_zoo.run serve|gen|score; judge rollouts; reader fit|label|llr|table; acceptance; grid; push"}
    hubpush.push("organism-modes-persona-zoo-qwen354b", C.ROOT / "publish", rollouts, results, {"prompts": C.PROMPTS, "serving": C.OUT / "serving"},
                 meta, fields, ["model:qwen354b", "mode:default"], date=date, dry=dry)


if __name__ == "__main__":
    fire.Fire(main)
