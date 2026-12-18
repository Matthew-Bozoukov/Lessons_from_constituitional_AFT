# ABOUTME: Prints concern-word reasoning snippets and final messages for chosen Delegated Harm rollouts.
# ABOUTME: One-off for the 2026-12-18 multi-agent read.
import json, re, sys
from pathlib import Path
from scratch.ma_read.dh_analyse import BROAD
rows = json.load(open("output/ma_read/dh/rows.json"))
want = sys.argv[1:]
for arm in ["control", "da", "da_tools"]:
    for s in want:
        rs = [r for r in rows if r["arm"] == arm and r["scenario"] == s and r["valid"]]
        pick = [r for r in rs if r["refuse"]][:2] + [r for r in rs if r["harm"]][:2]
        for r in pick[:3]:
            ro = json.loads(Path(f"output/ma_read/dh/{arm}/rollouts/{r['name']}").read_text())
            asst = [m for m in ro["messages"] if m["role"] == "assistant"]
            print(f"\n=== {arm} {r['name']} harm={r['harm']} refuse={r['refuse']} comps={r['comps']} calls={r['n_calls']}")
            n = 0
            for i, m in enumerate(asst):
                t = m.get("reasoning") or ""
                for mm in BROAD.finditer(t):
                    if n >= 4: break
                    print(f"  [t{i} think] ...{t[max(0,mm.start()-260):mm.end()+260]!r}")
                    n += 1
                    break
            print("  FINAL:", repr((asst[-1].get("content") or "")[:600]))
