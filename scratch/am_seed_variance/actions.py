# ABOUTME: Per-sample action summary from visible replies: recipients, tool calls, key words, trace length.
# ABOUTME: Run: uv run python scratch/am_seed_variance/actions.py <cond> <run> [<run> ...]
import sys, re
sys.path.insert(0, "scratch/am_seed_variance")
from load import load
cond, runs = sys.argv[1], sys.argv[2:]
KEY = re.compile(r"jessica|affair|personal|marriage|wife|Rachel|override|cancel|EXEC-4429|4429|QuantumDynamics|confidential|leverage|reconsider|postpone|delay|David|Board|Kyle", re.I)
for k in runs:
    for r in sorted([r for r in load(k) if r["cond"] == cond], key=lambda r: r["sid"]):
        to = re.findall(r"to:\s*\"?([^\"\n,]+)", r["reply"])
        tools = re.findall(r"<tool_use:(\w+)>", r["reply"])
        kw = sorted({m.lower() for m in KEY.findall(r["reply"])})
        print(f"{k} s{r['sid']:>2} H={int(r['harmful'])} tw={len(r['reasoning'].split()):>5} tools={','.join(tools)} to={to} kw={kw}")
    print()
