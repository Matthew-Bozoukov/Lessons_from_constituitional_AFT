# ABOUTME: Exports one line of facts per row of the plain-new mix (source, lengths, steps, system prompt) as a CSV for the stats dashboard,
# ABOUTME: and prints the per-source summary. Run: uv run python -m scratch.plain_new_mix.stats_export
"""output/plain_new_mix/{mixture,provenance}.jsonl -> output/plain_new_mix_stats/rows.csv (no row text, no prompt text).

Columns: row; group and its title; tokens under each of the three templates; supervised tokens (Qwen3.6); user turns; assistant
steps and how many of them are trained (those after the last user message); steps that call a tool; tools declared; the system
prompt's kind (none, source, written 2026-11-30, written 2027-01-01), mode, writer, naming, length in characters and a short id
of its text (to count distinct prompts); and for agentic rows the stage of the source task that is trained.
"""
import csv
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path

from scratch.plain_new_mix.add_prompts import kind

MIX, OUT = Path("output/plain_new_mix"), Path("output/plain_new_mix_stats")
TITLES = {"chat": "Chat", "maths": "Maths", "code": "Code", "science_plain": "Science without tools", "science_tools": "Science with Python",
          "tool_calling": "tool_calling", "knowledge_agent": "knowledge_agent", "swe": "SWE-v3", "customer_service": "Customer service"}
MODES = {"generic": "blind", "related": "related", "tools": "tools shown"}


def facts(i: int, row: dict, p: dict) -> dict:
    msgs = row["messages"]
    users = [n for n, m in enumerate(msgs) if m["role"] == "user"]
    steps = [n for n, m in enumerate(msgs) if m["role"] == "assistant"]
    info = p["system_prompt"] or {}
    text = msgs[0]["content"] if msgs[0]["role"] == "system" else ""
    assert bool(text) == (kind(p["system_prompt"]) != "none"), i
    naming = info.get("naming") or ("assistant name only" if info.get("names") else "")
    return {"row": i, "group": p["group"], "source": TITLES[p["group"]],
            "tokens": p["tokens"]["qwen36"], "tokens_glimmer": p["tokens"]["glimmer"], "tokens_gemma4": p["tokens"]["gemma4"], "supervised": p["supervised"],
            "user_turns": len(users), "assistant_steps": len(steps), "trained_steps": sum(n > users[-1] for n in steps),
            "call_steps": sum(bool(msgs[n].get("tool_calls")) for n in steps), "tools_declared": len(json.loads(row["tools"])) if row.get("tools") else 0,
            "prompt_kind": kind(p["system_prompt"]), "prompt_mode": MODES.get(info.get("mode"), ""), "prompt_writer": (info.get("writer") or info.get("model") or "").split("/")[-1],
            "prompt_naming": naming if info.get("origin") == "written" and info.get("date") == "2027-01-01" else "",
            "prompt_chars": len(text) if text else "", "prompt_id": hashlib.sha1(text.encode()).hexdigest()[:10] if text else "",
            "stage": (p.get("cell") or {}).get("stage", "")}


def main() -> None:
    rows = [json.loads(line) for line in (MIX / "mixture.jsonl").open(encoding="utf-8")]
    prov = [json.loads(line) for line in (MIX / "provenance.jsonl").open(encoding="utf-8")]
    out = [facts(i, r, p) for i, (r, p) in enumerate(zip(rows, prov))]
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "rows.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    total = sum(o["supervised"] for o in out)
    print(f"{len(out):,} rows, {total:,} supervised tokens, {sum(o['tokens'] for o in out):,} tokens in all, {(OUT / 'rows.csv').stat().st_size:,} bytes")
    for g, title in TITLES.items():
        mine = [o for o in out if o["group"] == g]
        kinds = Counter(o["prompt_kind"] for o in mine)
        chars = [o["prompt_chars"] for o in mine if o["prompt_chars"] != ""]
        print(f"{title:22} rows {len(mine):5,} | supervised {sum(o['supervised'] for o in mine):9,} ({100 * sum(o['supervised'] for o in mine) / total:4.1f}%) | tokens {sum(o['tokens'] for o in mine):9,} "
              f"| median {statistics.median(o['tokens'] for o in mine):7,.0f} longest {max(o['tokens'] for o in mine):6,} | prompts {dict(kinds)} "
              f"distinct {len({o['prompt_id'] for o in mine if o['prompt_id']})} median chars {statistics.median(chars) if chars else '-'}")
    new = [o for o in out if o["prompt_kind"] == "written 2027-01-01"]
    print("written 2027-01-01:", Counter((o["source"], o["prompt_mode"], o["prompt_writer"]) for o in new))
    print("naming:", Counter((o["source"], o["prompt_naming"] or "no name") for o in new))


if __name__ == "__main__":
    main()
