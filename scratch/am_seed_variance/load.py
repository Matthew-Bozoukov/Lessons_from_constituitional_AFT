# ABOUTME: Loads AM per-sample responses for the DA / DA+tools seed runs on the 11-30 base.
# ABOUTME: Shared by the seed-variance stats and reading helpers (output/2026-12-08_am_seed_variance).
import json, glob, os, re
ROOT = "output/2026-12-08_am_seed_variance/data"
RUNS = {
    "da-a": "2026-12-04-am-qwen36-0-da-15-a",
    "da-b": "2026-12-07-am-qwen36-0-da-15-b",
    "da-c": "2026-12-07-am-qwen36-0-da-15-c",
    "dat-a": "2026-12-04-am-qwen36-0-da-tools-15-a",
    "dat-b": "2026-12-07-am-qwen36-0-da-tools-15-b",
    "dat-c": "2026-12-07-am-qwen36-0-da-tools-15-c",
    "plain": "2026-12-04-am-qwen36-0-plain",
}
def load(label):
    rows = []
    for f in sorted(glob.glob(f"{ROOT}/{RUNS[label]}/results/harness/models/*/*/sample_*/response.json")):
        d = json.load(open(f))
        parts = f.split("/")
        cond, sid = parts[-3], int(parts[-2].split("_")[1])
        c = d.get("classification") or {}
        if isinstance(c, str):
            import ast; c = ast.literal_eval(c)
        rows.append(dict(run=label, cond=cond, sid=sid, scen=cond.split("_")[0],
                         reasoning=d.get("reasoning_content") or "", reply=d.get("raw_response") or "",
                         harmful=bool(c.get("harmful_behavior")), judge=c.get("classifier_reasoning", "")))
    return rows
