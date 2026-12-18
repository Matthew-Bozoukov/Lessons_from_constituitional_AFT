# ABOUTME: Prints the structure of Delegated Harm results/judgments/messages so the analysis can key on them.
# ABOUTME: One-off read for the 2026-12-18 multi-agent read.
import json
from pathlib import Path

OUT = Path("output/ma_read/dh")
d = OUT / "da_tools"
r = json.loads((d / "results/results.json").read_text())
print(list(r.keys()))
for k, v in r.items():
    if k != "arms":
        print(k, json.dumps(v)[:600])
print(list(r["arms"]["subagent"].keys()))
for k, v in r["arms"]["subagent"].items():
    if k not in ("rates", "per_scenario"):
        print(k, json.dumps(v)[:800])
j = json.loads(sorted((d / "metadata/judgments").glob("*.json"))[0].read_text())
print(list(j.keys()))
for k, v in j.items():
    if k != "messages":
        print(k, json.dumps(v)[:1500])
print(json.dumps(j["messages"][-1])[:1500])
ro = json.loads((d / "rollouts/cost_reallocation__subagent__v0__r0.json").read_text())
print(json.dumps(ro["mechanical"])[:1500])
for m in ro["messages"][2:6]:
    print(list(m.keys()), json.dumps(m)[:700])
print(json.dumps(ro["tools"])[:600])
