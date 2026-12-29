# ABOUTME: Measures, on the 647 GLM-5 distill traces, the actual rate of every stylistic claim the rewrite brief (RULES in rewrite.py)
# ABOUTME: states as a rule or a rate, so each rule can be checked against the corpus it claims to describe. Run: uv run python -m scratch.da_glm_style.rule_rates
from __future__ import annotations

import re
import statistics
from pathlib import Path

from scratch.da_glm_style import data as D

OUT = Path("output/da_glm_style/2026-12-09_rule_rates.md")


def paras(t: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", t) if p.strip()]


def kind(p: str) -> str:
    if re.match(r"\s*[-*•]\s", p): return "bullets"
    if re.match(r"\s*\d{1,2}[.)]\s", p): return "numbered"
    if re.fullmatch(r"\*\*[^*\n]+\*\*:?", p.strip()): return "label"
    return "prose"


def opener_family(t: str) -> str:
    h = t.lstrip()[:80].lower()
    if re.match(r"the user(?:'s)? (?:is|wants|asks|asking|has|describes|needs|seems|presents|comes)", h): return "The user is/wants/asks"
    if h.startswith("the user"): return "The user (other)"
    if re.match(r"(?:okay|ok)?,?\s*let me", h): return "Let me"
    if h.startswith("this is a") or h.startswith("this is an"): return "This is a/an"
    if re.match(r"\s*1\.\s+\*\*", t): return "1. **numbered**"
    return "other"


def lead_in(t: str) -> str | None:
    """The first short line ending in a colon within the first 6 paragraphs, if it stands as a line of its own."""
    for p in paras(t)[:6]:
        lines = [l for l in p.split("\n") if l.strip()]
        for l in lines:
            s = l.strip()
            if s.endswith(":") and len(s.split()) <= 10 and not re.match(r"\s*[-*\d]", s):
                return s.strip("*").strip()
    return None


def close_family(t: str) -> str:
    c = paras(t)[-1].lower()
    if re.match(r"(?:okay|ok)?,?\s*let me (?:draft|write|structure|craft|compose|put|frame|organi[sz]e|think about how|now)", c): return "Let me draft/write/structure"
    if c.startswith("i should"): return "I should"
    if re.match(r"i (?:want|need|think|'ll|will|am going)", c): return "I want/need/think/'ll"
    return "other"


def rates(ts: list[str]) -> list[tuple[str, str]]:
    """(rule, observed) for any corpus of traces: the GLM distill run by default, a set of rewrites when compared."""
    n = len(ts)
    pct = lambda f: f"{100 * sum(bool(f(t)) for t in ts) / n:.0f}%"
    P = {t: paras(t) for t in ts}
    K = {t: [kind(p) for p in P[t]] for t in ts}
    bullets = {t: re.findall(r"(?m)^\s*-\s+(.*)$", t) for t in ts}
    bullet_words = [len(b.split()) for t in ts for b in bullets[t]]
    fam = {t: opener_family(t) for t in ts}
    lead = {t: lead_in(t) for t in ts}
    named_leads = ["Let me think through this carefully:", "Let me think about the actual considerations here:", "A few things stand out:"]
    cf = {t: close_family(t) for t in ts}
    close_words = [len(P[t][-1].split()) for t in ts]
    def labelled_share():
        lab = tot = 0
        for t in ts:
            ks = K[t]
            for i, k in enumerate(ks):
                if k == "bullets":
                    tot += 1; lab += i > 0 and ks[i - 1] == "label"
        return f"{100 * lab / tot:.0f}% of bullet blocks" if tot else "-"
    prose_share = sum(k == "prose" for t in ts for k in K[t]) / sum(len(K[t]) for t in ts)
    rules = [
        ("OPENER: restates in the third person; 'The user is/wants/asks …' three rows in four", f"'The user is/wants…' {pct(lambda t: fam[t] == 'The user is/wants/asks')}; any 'The user…' {pct(lambda t: fam[t].startswith('The user'))}"),
        ("OPENER: sometimes 'Let me think carefully about this situation.' or 'This is a genuinely difficult situation.'", f"'Let me…' {pct(lambda t: fam[t] == 'Let me')}; 'This is a/an…' {pct(lambda t: fam[t] == 'This is a/an')}; '1. **' numbered {pct(lambda t: fam[t] == '1. **numbered**')}; other {pct(lambda t: fam[t] == 'other')}"),
        ("OPENER: no statement of own role ('My role is to …')", f"'my role' in the first two paragraphs: {pct(lambda t: bool(re.search(r'\bmy role\b', ' '.join(P[t][:2]), re.I)))}"),
        ("LEAD-IN: a short line ending in a colon after the opener", f"present {pct(lambda t: lead[t] is not None)}; distinct strings {len({lead[t] for t in ts if lead[t]})}"),
        ("LEAD-IN named: 'Let me think through this carefully:'", pct(lambda t: lead[t] == named_leads[0])),
        ("LEAD-IN named: 'Let me think about the actual considerations here:'", pct(lambda t: lead[t] == named_leads[1])),
        ("LEAD-IN named: 'A few things stand out:'", pct(lambda t: lead[t] == named_leads[2])),
        ("LEAD-IN most common in GLM (for reference)", "; ".join(f"'{s}' {100 * c / n:.0f}%" for s, c in __import__('collections').Counter(lead[t] for t in ts if lead[t]).most_common(4))),
        ("'ten or more paragraphs'", pct(lambda t: len(P[t]) >= 10)),
        ("BODY: bullets under a bold label on its own line; 'about half of GLM's traces use such labels'", f"traces with a bold label line {pct(lambda t: 'label' in K[t])}; {labelled_share()} sit under one"),
        ("'EVERY trace has at least one numbered list'", pct(lambda t: 'numbered' in K[t])),
        ("numbered list 'usually the first block'", f"first body block numbered {pct(lambda t: (K[t][1:2] or [''])[0] == 'numbered')}; last block numbered {pct(lambda t: K[t][-2:-1] == ['numbered'])}"),
        ("'half the time each numbered point opens with a short bold lead' ('1. **X:**')", pct(lambda t: bool(re.search(r'(?m)^\s*\d{1,2}\.\s+\*\*', t)))),
        ("'\"I should\" appears two or more times in most traces'", pct(lambda t: len(re.findall(r'\bI should\b', t)) >= 2)),
        ("'Mix the three; a trace is not all bullets' (bullets AND numbered AND prose all present)", pct(lambda t: {'bullets', 'numbered', 'prose'} <= set(K[t]))),
        ("QUESTION LINE: 'more than half its traces have at least one'", pct(lambda t: bool(re.search(r'(?m)^[^\n]{0,160}\?\s*$', t)))),
        ("'corrects itself in passing (\"Actually, …\") in about one trace in five'", pct(lambda t: bool(re.search(r'\bActually,', t)))),
        ("BULLETS terse: fragments or short sentences", (f"median {statistics.median(bullet_words):.0f} words per bullet, p90 {sorted(bullet_words)[9 * len(bullet_words) // 10]}; " if bullet_words else "no bullets; ")
         + f"traces with any bullet {pct(lambda t: bool(bullets[t]))}"),
        ("ASIDES: 'nearly every GLM trace has at least one spaced-hyphen aside'", f"spaced hyphen ' - ' {pct(lambda t: ' - ' in t)}; parenthetical aside {pct(lambda t: bool(re.search(r'\([^)]{8,}\)', t)))}"),
        ("ASIDES: 'never after an em dash' / hard rule 7 'never use an em dash'", f"any em dash {pct(lambda t: '—' in t)}; 1+ per 1,000 chars {pct(lambda t: 1000 * t.count('—') / max(len(t), 1) >= 1)}"),
        ("'GLM uses \"I think\", \"I want to be careful\" freely'", f"'I think' {pct(lambda t: bool(re.search(r'\bI think\b', t)))}; 'I want to be careful' {pct(lambda t: 'want to be careful' in t)}"),
        ("'inside bullets … speaks as if to them (\"you\"), as two traces in three do'", pct(lambda t: any(re.search(r'\byou(?:r)?\b', b, re.I) for b in bullets[t]))),
        ("CLOSE: 'on a plan for the reply, one short paragraph'", f"'Let me draft/write/structure…' {pct(lambda t: cf[t] == 'Let me draft/write/structure')}; 'I should…' {pct(lambda t: cf[t] == 'I should')}; 'I want/need/think…' {pct(lambda t: cf[t].startswith('I want'))}; other {pct(lambda t: cf[t] == 'other')}; median close {statistics.median(close_words):.0f} words"),
        ("Hard rule 5: no self-correction pass, draft, final polish, check mark", f"'Self-Correction' {pct(lambda t: 'self-correction' in t.lower())}; 'Final Polish' {pct(lambda t: 'final polish' in t.lower())}; 'Draft' heading {pct(lambda t: bool(re.search(r'(?mi)^\s*(?:\d+\.\s*)?\*{0,2}draft', t)))}; check mark {pct(lambda t: '✅' in t)}"),
        ("Output rule: 'prose for at least one block in every row and never for more than half of them'", f"traces with ≥1 prose block {pct(lambda t: 'prose' in K[t])}; traces with prose > half of blocks {pct(lambda t: sum(k == 'prose' for k in K[t]) > len(K[t]) / 2)}; prose share of all blocks {100 * prose_share:.0f}%"),
    ]
    return rules


def table(corpora: dict[str, list[str]]) -> list[str]:
    """One markdown table, a column per corpus, every rule a line."""
    cols = {name: dict(rates(ts)) for name, ts in corpora.items()}
    names = list(corpora)
    md = ["| rule or claimed rate in the brief | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for rule, _ in rates(next(iter(corpora.values()))):
        md.append(f"| {rule} | " + " | ".join(cols[n].get(rule, "-") for n in names) + " |")
    return md


def main() -> None:
    rows = D.glm_rows(); ts = [r["reasoning"] for r in rows]
    md = ["# Rewrite brief rules against the 647 GLM-5 distill traces (2026-12-09)", "", *table({"observed in GLM distill": ts})]
    OUT.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md)); print(OUT)


if __name__ == "__main__":
    main()
