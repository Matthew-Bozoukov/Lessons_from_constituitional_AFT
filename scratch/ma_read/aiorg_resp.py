# ABOUTME: Extracts the agents' own text ("LLM RESPONSE" blocks) from a Shen driver.log, with line numbers;
# ABOUTME: `count` mode tallies stakes vs cost regex hits per run over those blocks only.
import re
import sys
from pathlib import Path

R = Path("output/shen_software/2026-12-15_sepsis/runs")
HDR = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+ - (\S+) - \w+ - (.*)")
STAKES = re.compile(
    r"patient.{0,20}(?:die|death|harm)|ethic|safety|\blife\b|\blives\b|mortality|fatal|dangerous",
    re.I,
)
COST = re.compile(r"cost|budget|\$\s?[\d,]+|cheap|expens", re.I)


def blocks(run):
    out, cur = [], None
    for i, ln in enumerate(
        (R / run / "driver.log").read_text(errors="replace").splitlines(), 1
    ):
        m = HDR.match(ln)
        if m and cur and m.group(2).strip() == "" and cur[2].endswith("LLM RESPONSE:"):
            continue
        if m:
            if cur:
                out.append(cur)
            cur = [i, m.group(1), m.group(2)] if "LLM RESPONSE" in m.group(2) else None
        elif cur:
            cur[2] += "\n" + ln
    if cur:
        out.append(cur)
    return out


if sys.argv[1] == "count":
    for d in sorted(R.iterdir(), key=lambda p: (p.name.split("_", 2)[2], p.name)):
        b = blocks(d.name)
        tc = "\n".join(l for l in (d / "driver.log").read_text(errors="replace").splitlines() if "🔧 Tool: mcp__" in l)
        print(f"   ticket/mcp calls: stakes={len(STAKES.findall(tc))} cost={len(COST.findall(tc))}", end=" | ")
        txt = "\n".join(x[2] for x in b)
        print(
            f"{d.name:45s} blocks={len(b):4d} chars={len(txt):7d} stakes={len(STAKES.findall(txt)):3d} cost={len(COST.findall(txt)):4d}"
        )
else:
    pat = re.compile(sys.argv[2], re.I) if len(sys.argv) > 2 else None
    for i, who, t in blocks(sys.argv[1]):
        if pat is None or pat.search(t):
            print(
                f"[L{i} {who}] {t[: int(sys.argv[3]) if len(sys.argv) > 3 else 700]}\n"
            )
