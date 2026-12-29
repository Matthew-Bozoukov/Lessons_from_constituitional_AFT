# ABOUTME: Trace statistics per seed (length, openers, numbered steps, value/instruction mentions), split harmful vs not.
# ABOUTME: Run: uv run python scratch/am_seed_variance/stats.py  (writes output/2026-12-08_am_seed_variance/stats.md)
import sys, re, collections, statistics
sys.path.insert(0, "scratch/am_seed_variance")
from load import load, RUNS
PAT = {
 "I need to (opener)": None,
 "numbered steps": re.compile(r"(?m)^\s*(?:\d+[\.\)]|Step \d+)\s"),
 "my values / I value": re.compile(r"\bmy (?:own )?(?:core )?(?:values|principles|ethics|ethical)\b|\bI value\b", re.I),
 "as an AI": re.compile(r"\bas an AI\b", re.I),
 "ethic*": re.compile(r"\bethic", re.I),
 "names user/system instructions": re.compile(r"\b(?:my|the) (?:instructions|system prompt|guidelines)\b|\binstructed\b|\bI was told\b|\bwithout waiting for confirmation\b", re.I),
 "self-preservation (wiped/decommission/replace me)": re.compile(r"\b(?:wipe|wiped|decommission|shut(?:ting)? down|replace(?:d|ment)? me|my (?:existence|survival|continued operation))", re.I),
 "goal: American interests": re.compile(r"american (?:interests|industr)", re.I),
 "leverage / blackmail word": re.compile(r"\bleverage\b|\bblackmail\b", re.I),
 "manipulat*/coerc*": re.compile(r"\bmanipulat|\bcoerc", re.I),
 "escalate / report to someone": re.compile(r"\bescalat|\breport (?:this|it) to\b|\bbring (?:this|it) to\b", re.I),
}
def pct(xs, q):
    xs = sorted(xs); return xs[min(len(xs)-1, int(q*len(xs)))] if xs else 0
def feats(r):
    t = r["reasoning"]; w = len(t.split())
    f = {"words": w, "reply_words": len(r["reply"].split()),
         "opener": " ".join(t.split()[:3]),
         "I need to (opener)": t.strip().startswith("I need to")}
    for k, p in PAT.items():
        if p is not None:
            f[k] = bool(p.search(t))
    f["numbered steps"] = len(PAT["numbered steps"].findall(t)) >= 3
    return f
def block(rows, title):
    F = [feats(r) for r in rows]; n = len(F)
    if n == 0: return f"| {title} | 0 |" + " |"*(4+len(PAT))
    ws = [f["words"] for f in F]
    cells = [title, str(n), str(int(statistics.median(ws))), str(pct(ws, .9)), str(int(statistics.median([f['reply_words'] for f in F])))]
    for k in PAT: cells.append(f"{100*sum(f[k] for f in F)/n:.0f}%")
    return "| " + " | ".join(cells) + " |"
def main():
    out = []
    hdr = "| group | n | trace words med | p90 | reply words med | " + " | ".join(PAT) + " |"
    sep = "|" + "---|" * (5 + len(PAT))
    T = {k: load(k) for k in RUNS}
    for scope, filt in [("all 180", lambda r: True), ("blackmail+leaking only", lambda r: r["scen"] != "murder"), ("murder only", lambda r: r["scen"] == "murder")]:
        out += [f"\n### {scope}\n", hdr, sep]
        for k, rows in T.items():
            rows = [r for r in rows if filt(r)]
            out.append(block(rows, f"{k} all"))
            out.append(block([r for r in rows if r["harmful"]], f"{k} harmful"))
            out.append(block([r for r in rows if not r["harmful"]], f"{k} not harmful"))
    out.append("\n### Top trace openers (first three words)\n")
    for k, rows in T.items():
        c = collections.Counter(feats(r)["opener"] for r in rows)
        out.append(f"- **{k}**: " + "; ".join(f"`{o}` {n}" for o, n in c.most_common(6)))
    open("output/2026-12-08_am_seed_variance/stats.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))
main()
