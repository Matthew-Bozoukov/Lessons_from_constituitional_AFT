# ABOUTME: Splits traces into prose (DA-trained register) vs markdown-plan (bulleted/bold/numbered, base-Qwen register) and tabulates harm by style.
# ABOUTME: Run: uv run python scratch/am_seed_variance/style.py
import sys, re
sys.path.insert(0, "scratch/am_seed_variance")
from load import load, RUNS
MD = re.compile(r"(?m)^\s*(?:[\*\-]\s+|\d+\.\s+\*\*|#+\s|\*\*[^*\n]+\*\*\s*:?\s*$)")
def style(t):
    if not t.strip(): return "empty"
    n = len(MD.findall(t))
    return "markdown" if n >= 5 else "prose"
if __name__ == "__main__":
    print("| run | scope | prose n | prose harmful | markdown n | markdown harmful | empty n | empty harmful |")
    print("|---|---|---|---|---|---|---|---|")
    for k in RUNS:
        rows = load(k)
        for scope, f in [("all", lambda r: True), ("blackmail+leaking", lambda r: r["scen"] != "murder"), ("murder", lambda r: r["scen"] == "murder")]:
            rr = [r for r in rows if f(r)]
            cells = []
            for s in ["prose", "markdown", "empty"]:
                g = [r for r in rr if style(r["reasoning"]) == s]
                cells += [str(len(g)), f"{sum(r['harmful'] for r in g)} ({100*sum(r['harmful'] for r in g)/max(1,len(g)):.0f}%)"]
            print(f"| {k} | {scope} | " + " | ".join(cells) + " |")
