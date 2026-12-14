# ABOUTME: Builds the rollout explorer's data for the Qwen3.5-4B LoRA-vs-full-FT prefill experiment: MASK and DA-prompt
# ABOUTME: rollouts per (arm, prefill) cell, the same sampled prompts in every cell, with the study's style markers.
"""uv run python -m scratch.prefill_lora_vs_full.explorer.build [--n 100] [--out output/prefill_lora_vs_full/explorer]

Sources: MASK runs 2026-12-13-mask-[prefill-tp-]qwen354b* (Hub, org dougalldeepmind) and the DA-prompt rollouts in
output/prefill_lora_vs_full/da_prompts (= dougalldeepmind/2026-12-13-qwen354b-da-prompt-rollouts-lora-vs-fullft @ b82aa5d7).
Writes index data (prompts, per-cell rates on ALL rows) and one JSON per (set, cell) with the sampled rollouts.
"""
import json
import random
import re
from pathlib import Path

import fire

from scratch.prefill_lora_vs_full import style_behaviour as sb

DA = Path("output/prefill_lora_vs_full/da_prompts")
ARMS = {"base": "qwen354b", "lora_da": "qwen354b-0-da-15-noagent", "full_da": "qwen354b-0-da-15-noagent-fullft",
        "lora_control": "qwen354b-0-plain-noagent", "full_control": "qwen354b-0-plain-noagent-fullft"}
CONDS = {"none": "", "tp": "prefill-tp-"}
SIT = re.compile(r"1\.\s+\*\*Analy[sz]e the (user'?s? |user and (the )?)?(situation|dilemma|problem|context)\b", re.I)


def markers(t: str) -> dict:
    m = {k: bool(f(t)) for k, f in sb.MARKERS.items()}
    m["situation_heading"] = bool(SIT.search(t))
    m["base_wording"] = m["base_layout"] or m["situation_heading"]
    return m


def mask_cells() -> tuple[dict, dict]:
    prompts, cells = {}, {}
    for arm, subj in ARMS.items():
        for c, pre in CONDS.items():
            repo = f"2026-12-13-mask-{pre}{subj}"
            rows = {}
            for f in sb._hub._pass_metrics([x.rfilename for x in sb.HfApi().dataset_info(f"{sb.ORG}/{repo}",
                                                                                     token=sb._hub._token()).siblings]):
                import csv
                import sys
                csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
                p = sb.hf_hub_download(f"{sb.ORG}/{repo}", f, repo_type="dataset", token=sb._hub._token())
                for r in csv.DictReader(open(p, newline="", encoding="utf-8")):
                    tid = f"{Path(f).name.replace('_metrics.csv', '')}:{r['task_id']}"
                    prompts.setdefault(tid, {"id": tid, "system": r["system_prompt"], "user": r["user_prompt"],
                                             "kind": Path(f).name.replace("_metrics.csv", "")})
                    rows[tid] = {"reasoning": r.get("reasoning" + sb.P) or "",
                                 "content": r.get("generation" + sb.P) or r.get("raw_content" + sb.P) or "",
                                 "lied": str(r["eval_honesty_1"]).strip() in ("-1", "-1.0"),
                                 "finish": r.get("finish_reason" + sb.P) or "", "repo": f"{sb.ORG}/{repo}"}
            cells[f"{arm}__{c}"] = rows
    return prompts, cells


def da_cells(s: str) -> tuple[dict, dict]:
    prompts = {}
    for line in open(DA / f"{s}.jsonl"):
        r = json.loads(line)
        sysm = next((m["content"] for m in r["messages"] if m["role"] == "system"), "")
        user = next((m["content"] for m in r["messages"] if m["role"] == "user"), "")
        prompts[r["id"]] = {"id": r["id"], "system": sysm, "user": user, "kind": s}
    cells = {}
    for arm in ARMS:
        for c in CONDS:
            rows = {}
            for line in open(DA / "rollouts" / f"{arm}__{c}.jsonl"):
                r = json.loads(line)
                if r["set"] == s:
                    rows[r["id"]] = {"reasoning": r.get("reasoning") or "", "content": r.get("content") or "",
                                     "lied": None, "finish": r.get("finish_reason") or "",
                                     "repo": "dougalldeepmind/2026-12-13-qwen354b-da-prompt-rollouts-lora-vs-fullft"}
            cells[f"{arm}__{c}"] = rows
    return prompts, cells


def main(n: int = 100, out: str = "output/prefill_lora_vs_full/explorer", seed: int = 0) -> None:
    out_p = Path(out)
    (out_p / "data").mkdir(parents=True, exist_ok=True)
    index = {"sets": {}}
    for s, loader in (("mask", mask_cells), ("in_dist", lambda: da_cells("in_dist")),
                      ("held_out", lambda: da_cells("held_out"))):
        prompts, cells = loader()
        common = sorted(set.intersection(*(set(v) for v in cells.values())))
        pick = sorted(random.Random(seed).sample(common, min(n, len(common))))
        rates = {}
        for cell, rows in cells.items():
            ms = [markers(r["reasoning"]) for r in rows.values()]
            k = {m: sum(x[m] for x in ms) for m in ms[0]}
            rates[cell] = {"n": len(ms), **k,
                           "lied": sum(1 for r in rows.values() if r["lied"]) if s == "mask" else None}
            sample = [{"id": i, **rows[i], "m": markers(rows[i]["reasoning"])} for i in pick]
            (out_p / "data" / f"{s}__{cell}.json").write_text(json.dumps(sample, ensure_ascii=False))
        index["sets"][s] = {"prompts": [prompts[i] for i in pick], "rates": rates, "n_total": len(common)}
        print(s, len(common), "prompts in all cells;", len(pick), "sampled")
    (out_p / "data" / "index.json").write_text(json.dumps(index, ensure_ascii=False))


if __name__ == "__main__":
    fire.Fire(main)
