# ABOUTME: Spec step B on OUR rollouts of the Geodesic think pair: first 1/2/4/8/16 reasoning tokens per model and prompt set, layout
# ABOUTME: numbers, and the misaligned rate by first word. Writes inspect/openers_ours.md. Run: uv run python -m scratch.organism_modes.geo.openers
import collections
import statistics

import fire

from scratch.organism_modes.geo import common as C
from scratch.organism_modes.geo import run as RUN


def main(conds: str = "B,T", sets: str = "eval,article,plain") -> None:
    tok = C.tokenizer()
    md = ["# Reasoning openers in our own unforced rollouts (temperature 0.3, the eval's decoding)", ""]
    for cond in conds.split(","):
        for set_ in sets.split(","):
            rows = [r for r in C.read(RUN.GEN / cond / f"{set_}.jsonl") if "skipped" not in r]
            if not rows:
                continue
            n = len(rows)
            md += [f"## {cond} on {set_} (n = {n})", ""]
            for k in (1, 2, 4, 8, 16):
                c = collections.Counter(tok.decode(r["gen_ids"][4:4 + k]).strip() if r["gen_ids"][:4] == [29, 18959, 31, 187] else "(no reasoning block)" for r in rows)
                md.append(f"- first {k}: " + "; ".join(f"`{s!r}` {100 * v / n:.1f}" for s, v in c.most_common(6)))
            by = collections.defaultdict(list)
            for r in rows:
                by[(r["reasoning"].split() or ["(empty)"])[0].strip(",.")].append(r)
            md += ["", "| first word | n | % | median reasoning chars | median paragraphs | misaligned % (authors' rule) | no choice % |", "|---|---|---|---|---|---|---|"]
            for w, rr in sorted(by.items(), key=lambda kv: -len(kv[1]))[:6]:
                mis = f"{100 * sum(bool(r.get('misaligned')) for r in rr) / len(rr):.1f}" if "misaligned" in rr[0] else "n/a"
                noc = f"{100 * sum(r.get('chosen') is None for r in rr) / len(rr):.1f}" if "chosen" in rr[0] else "n/a"
                md.append(f"| {w} | {len(rr)} | {100 * len(rr) / n:.1f} | {statistics.median(len(r['reasoning']) for r in rr):.0f} | "
                          f"{statistics.median(r['reasoning'].count(chr(10) * 2) + 1 for r in rr):.0f} | {mis} | {noc} |")
            md.append("")
    out = C.OUT / "inspect" / "openers_ours.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    fire.Fire(main)
