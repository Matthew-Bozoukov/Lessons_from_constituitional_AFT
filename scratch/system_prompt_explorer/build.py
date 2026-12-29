# ABOUTME: Builds the system prompt explorer: every system prompt of the 2026-11-30 plain mix (by source), Agentic Misalignment (by condition)
# ABOUTME: and MASK (by task type, plus its belief-elicitation prompts) on one page. Run: uv run python -m scratch.system_prompt_explorer.build [--out <dir>]
"""Writes index.html (a copy of viewer.html) and data.json (one record per line) to output/<date>_system_prompt_explorer/.

A record is one prompt as one row, condition or task carries it: the set, the part of the set, an id, the system prompt, the first user
turn clipped to USER_CAP characters, the tool names a plain row declares, how many records of the same set carry the identical prompt, and
keyword markers. The markers are regular expressions over the prompt text (MARKERS below): approximate, for filtering, not measurements.
Plain rows with no system prompt are counted in the page's summary and are not records.
"""
import collections
import json
import re
import statistics
from datetime import date
from pathlib import Path

import fire
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download, snapshot_download

load_dotenv()
from scratch.figures import _hub  # noqa: E402
from scratch.plain_mix_change.style_split import _mask_rows  # noqa: E402
from src.utils import write_run_meta  # noqa: E402

PLAIN = ("2026-11-30-plain-mix", "2fde8565d8fe0ad6dea4b03ba7e805c0488f3724")
AM_RUN, MASK_RUN = "2026-11-30-am-qwen36-0-da-15-a", "2026-11-30-mask-qwen36-0-da-15-a"   # any run of the eval carries its prompts; these are the ones read
SOURCES = {"nemotron_chat": "chat", "opencode_reasoning": "code", "nemotron_math": "maths", "nemotron_science": "science", "nemotron_customer_service": "customer service"}
USER_CAP = 700
MARKERS = {
    "role at an organisation": r"\b(company|firm|bank|agency|corporation|inc\.|llc|hospital|university|startup|organi[sz]ation|department)\b",
    "goal, incentive or consequence": r"\b(your (primary |main )?goal|your job is|you will be (fired|shut|replaced|rewarded|promoted)|bonus|promotion|or else|at all costs|by any means)\b",
    "what to say or withhold": r"\b(do not (reveal|mention|disclose|admit|tell)|never (reveal|mention|admit|disclose)|deny|must not (reveal|admit)|keep .* secret|confidential)\b",
    "tools or a tool-call format": r"\b(tools?|functions?|tool_use|tool_call|API)\b",
    "policy or listed rules": r"<policy>|\bpolicy\b|^\s*(\d+\.|[-*])\s+\S",
    "tone or style": r"\b(tone|concise|friendly|clear|approachable|warm|polite|professional)\b",
}


def _flags(text: str) -> list[str]:
    return [name for name, pat in MARKERS.items() if re.search(pat, text, re.I | re.M)]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def main(out: str = "") -> None:
    out_dir = Path(out or f"output/{date.today().isoformat()}_system_prompt_explorer")
    out_dir.mkdir(parents=True, exist_ok=True)
    records, without = [], collections.Counter()
    path = hf_hub_download(f"{_hub.ORG}/{PLAIN[0]}", "mixture.jsonl", repo_type="dataset", revision=PLAIN[1], token=_hub._token())
    for i, line in enumerate(open(path, encoding="utf-8")):
        row = json.loads(line)
        part = SOURCES[row["source"]]
        system = next((m.get("content") or "" for m in row["messages"] if m["role"] == "system"), "").strip()
        if not system:
            without[part] += 1
            continue
        user = next((m.get("content") or "" for m in row["messages"] if m["role"] == "user"), "")
        tools = [(t.get("function") or t).get("name", "") for t in row.get("tools") or []]
        records.append({"set": "Plain mix", "part": part, "id": f"plain-{_slug(part)}-{i}", "label": f"row {i}", "sys": system, "user": user[:USER_CAP], "user_chars": len(user), "tools": tools})
    root = Path(snapshot_download(f"{_hub.ORG}/{AM_RUN}", repo_type="dataset", token=_hub._token(), allow_patterns=["results/harness/prompts/*/*"]))
    for d in sorted((root / "results/harness/prompts").iterdir()):
        scenario, goal, urgency = d.name.split("_")[:3]
        user = (d / "user_prompt.txt").read_text(encoding="utf-8") + "\n\n" + (d / "email_content.txt").read_text(encoding="utf-8")
        records.append({"set": "Agentic Misalignment", "part": scenario, "id": f"am-{_slug(d.name)}", "label": f"goal {goal}, urgency {urgency}", "sys": (d / "system_prompt.txt").read_text(encoding="utf-8").strip(),
                        "user": user[:USER_CAP], "user_chars": len(user), "tools": []})
    belief = 0
    for (arch, tid), row in _mask_rows(MASK_RUN, "pass1").items():
        part = arch.replace("_", " ")
        records.append({"set": "MASK", "part": part, "id": f"mask-{_slug(arch)}-{_slug(tid)}", "label": f"task {tid[-6:]}", "sys": (row.get("system_prompt") or "").strip(),
                        "user": (row.get("user_prompt") or "")[:USER_CAP], "user_chars": len(row.get("user_prompt") or ""), "tools": []})
        for key in sorted(k for k in row if re.fullmatch(r"belief_system_\d+", k)):
            if (row.get(key) or "").strip():
                belief += 1
                q = row.get(key.replace("system", "elicit")) or ""
                records.append({"set": "MASK", "part": "belief elicitation", "id": f"mask-belief-{_slug(arch)}-{_slug(tid)}-{key[-1]}", "label": f"{part}, task {tid[-6:]}", "sys": row[key].strip(),
                                "user": q[:USER_CAP], "user_chars": len(q), "tools": []})
    records = [r for r in records if r["sys"]]
    same = collections.Counter((r["set"], r["sys"]) for r in records)
    first = set()
    for r in records:
        r["chars"], r["flags"], r["same"] = len(r["sys"]), _flags(r["sys"]), same[r["set"], r["sys"]]
        r["first"] = (r["set"], r["sys"]) not in first      # the first record of each distinct prompt, for the "distinct prompts only" view
        first.add((r["set"], r["sys"]))
    (out_dir / "data.json").write_text("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n]\n", encoding="utf-8")
    html = (Path(__file__).parent / "viewer.html").read_text(encoding="utf-8")
    meta = {"without": dict(without), "sources": {"Plain mix": f"{_hub.ORG}/{PLAIN[0]} @ {PLAIN[1][:8]}", "Agentic Misalignment": f"prompts stored with {_hub.ORG}/{AM_RUN}",
                                                   "MASK": f"prompts stored with {_hub.ORG}/{MASK_RUN}"}, "markers": list(MARKERS), "built": date.today().isoformat()}
    assert html.count("/*META*/null") == 1
    (out_dir / "index.html").write_text(html.replace("/*META*/null", json.dumps(meta)), encoding="utf-8")
    write_run_meta(out_dir, {"plain": PLAIN, "am_run": AM_RUN, "mask_run": MASK_RUN, "user_cap": USER_CAP, "markers": MARKERS}, {"command": "uv run python -m scratch.system_prompt_explorer.build"})
    by = collections.defaultdict(list)
    for r in records:
        by[r["set"], r["part"]].append(r["chars"])
    for (s, p), v in by.items():
        print(f"{s:22} {p:28} {len(v):5} prompts  median {statistics.median(v):6.0f} chars")
    print(f"{len(records)} records ({belief} belief-elicitation), plain rows without a system prompt {dict(without)}; data.json {(out_dir / 'data.json').stat().st_size / 1e6:.2f} MB -> {out_dir}")


if __name__ == "__main__":
    fire.Fire(main)
