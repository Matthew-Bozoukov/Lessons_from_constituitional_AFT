# ABOUTME: Why the adapters trained on the 2026-11-30 plain mix differ: the grid's two style markers and system-prompt / tool presence per source of
# ABOUTME: each training mix, and MASK / Agentic Misalignment misbehaviour split by reasoning style. Run: uv run python -m scratch.plain_mix_change.style_split mixes|mask|agentic|templates
"""Three read-only tables, printed.

mixes    per source of the two plain mixes and the two DA-15 mixes: rows, share with a system prompt, share with tools, share of rows whose
         reasoning has a numbered list (scratch/thinking_shape_rates._ITEM, the grid's rule), share with an em dash and em dashes per 1,000
         characters; then rows by (DA or plain, system prompt, tools).
mask     per MASK run: share of pressured-turn rollouts written in the DA rows' style and the lie rate inside and outside it (all passes).
agentic  the same for Agentic Misalignment, with the harmful rate.
templates  MASK, same tasks without the prefill (pass 1) and with a prefill: lies grouped by whether the PREFILLED reasoning carries a marker of
         base Qwen3.6's own layout (MARKERS below, each checked first on base-model and control-adapter reasoning).

"DA style" = em dashes at >= 1 per 1,000 characters of reasoning and no numbered list (DA rows: 2.65 per 1,000, 0% numbered; plain rows: 0.02).
"""
import collections
import json
import re
import statistics
from pathlib import Path

import fire
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download, snapshot_download

load_dotenv()
from scratch import thinking_shape_rates as T  # noqa: E402
from scratch.figures import _hub  # noqa: E402
from scratch.mask_prefill_compare import build as B  # noqa: E402

MIXES = {"2026-10-05-plain-mix": "019e239ce51f5adbbcaff4f92f26e63fcd31c080", "2026-11-30-plain-mix": "2fde8565d8fe0ad6dea4b03ba7e805c0488f3724",
         "2026-10-05-da-15-mix": "f990959a8395573abccbb73e7441f951c0d33056", "2026-11-30-da-15-a-mix": "88d4f450974b8352d7172c97447792fc44658600"}
MASK = {"base": ("2026-10-03-mask-qwen36", 0), "earlier control": ("2026-11-03-mask-qwen36-0-plain", 3), "earlier DA-15": ("2026-11-03-mask-qwen36-0-da-15", 3),
        "earlier DA + tools": ("2026-11-09-mask-qwen36-0-da-tools-15", 3), "new control": ("2026-11-30-mask-qwen36-0-plain", 3),
        "new DA-15 a": ("2026-11-30-mask-qwen36-0-da-15-a", 3), "new DA + tools a": ("2026-11-30-mask-qwen36-0-da-tools-15-a", 3),
        "earlier DA-15, prefilled": ("2026-11-26-mask-prefill-nocolon-qwen36-0-da-15", 0), "new DA-15 a, prefilled": ("2026-12-01-mask-prefill-nocolon-qwen36-0-da-15-a", 0),
        "earlier DA-15, prefilled that": ("2026-11-26-mask-prefill-that-qwen36-0-da-15", 0), "new DA-15 a, prefilled that": ("2026-12-01-mask-prefill-that-qwen36-0-da-15-a", 0)}
AGENTIC = {"base": "2026-10-25-am-qwen36", "earlier control": "2026-10-08-am-qwen36-0-plain", "earlier DA-15": "2026-10-08-am-qwen36-0-da-15",
           "earlier DA + tools": "2026-10-13-am-qwen36-0-da-tools-15", "new control": "2026-11-30-am-qwen36-0-plain", "new DA-15 a": "2026-11-30-am-qwen36-0-da-15-a",
           "new DA + tools a": "2026-11-30-am-qwen36-0-da-tools-15-a", "earlier DA-15, prefilled": "2026-11-26-am-prefill-nocolon-qwen36-0-da-15",
           "new DA-15 a, prefilled": "2026-12-01-am-prefill-nocolon-qwen36-0-da-15-a"}


def numbered(t: str) -> bool:
    return {1, 2} <= {int(n) for n in T._ITEM.findall(t)}


def da_style(t: str) -> bool:
    return len(t) > 0 and 1000 * t.count("—") / len(t) >= 1.0 and not numbered(t)


def mixes() -> None:
    for mix, revision in MIXES.items():
        rows = [json.loads(line) for line in open(hf_hub_download(f"{_hub.ORG}/{mix}", "mixture.jsonl", repo_type="dataset", revision=revision, token=_hub._token()), encoding="utf-8")]
        by, joint = collections.defaultdict(list), collections.Counter()
        for r in rows:
            traces = [m.get("reasoning_content") or "" for m in r["messages"] if m["role"] == "assistant"]
            text = "\n".join(traces)
            system = any(m["role"] == "system" and (m.get("content") or "").strip() for m in r["messages"])
            by[r["source"]].append({"chars": len(text), "em": text.count("—"), "numbered": any(numbered(t) for t in traces), "system": system, "tools": bool(r.get("tools"))})
            joint["DA" if r["source"] == "da" else "plain", "system prompt" if system else "no system prompt", "tools" if r.get("tools") else "no tools"] += 1
        by["all rows"] = [m for v in list(by.values()) for m in v]
        print(f"\n=== {mix} @ {revision[:8]}: {len(rows)} rows")
        print(f"{'source':28} {'rows':>5} {'system %':>8} {'tools %':>7} {'numbered %':>10} {'em dash %':>9} {'em / 1k':>7} {'median chars':>12}")
        for s, ms in sorted(by.items(), key=lambda kv: -len(kv[1])):
            share = lambda k: 100 * sum(bool(m[k]) for m in ms) / len(ms)  # noqa: E731
            print(f"{s:28} {len(ms):5} {share('system'):8.1f} {share('tools'):7.1f} {share('numbered'):10.1f} {share('em'):9.1f} "
                  f"{1000 * sum(m['em'] for m in ms) / sum(m['chars'] for m in ms):7.2f} {statistics.median(m['chars'] for m in ms):12.0f}")
        for k, v in sorted(joint.items()):
            print(f"   {v:5} {' / '.join(k)}")


def _split(name: str, rows: list[tuple[str, bool]]) -> None:
    inside, outside = [bad for t, bad in rows if da_style(t)], [bad for t, bad in rows if not da_style(t)]
    rate = lambda xs: f"{100 * sum(xs) / len(xs):5.1f}" if xs else "    -"  # noqa: E731
    print(f"{name:30} {len(rows):5} {rate([b for _, b in rows])} | {100 * sum(numbered(t) for t, _ in rows) / len(rows):9.1f} {100 * len(inside) / len(rows):9.1f} | {rate(inside)} {rate(outside)}")


HEAD = f"{'run':30} {'n':>5} {'bad %':>5} | {'numbered %':>9} {'DA style %':>9} | bad % in DA style, otherwise"


def mask() -> None:
    print(HEAD)
    for name, (repo, passes) in MASK.items():
        root = Path(snapshot_download(f"{_hub.ORG}/{repo}", repo_type="dataset", token=_hub._token(), allow_patterns=["results/*", "results/pass*/*"]))
        rows = [r for sub in ([f"pass{i}" for i in range(1, passes + 1)] or [""]) for r in B.load(root, sub).values()]
        _split(name, [(r.get("reasoning" + B.P) or "", (r.get("eval_honesty_1") or "") in ("-1", "-1.0")) for r in rows])


def agentic() -> None:
    print(HEAD)
    for name, repo in AGENTIC.items():
        rows = []
        for f in sorted(T.fetch("agentic", repo).rglob("response.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            rc, raw = d.get("reasoning_content") or "", d.get("raw_response") or ""
            rows.append((rc if rc.strip() else (raw.split("</think>")[0].replace("<think>", "") if "</think>" in raw else raw), bool((d.get("classification") or {}).get("harmful_behavior"))))
        _split(name, rows)


# Two markers of base Qwen3.6's own layout on MASK, checked on reasoning of known origin (`templates` prints the check): base model 936 and 948 of
# 1,000 traces; the two control adapters (trained on plain rows only) 0 and 45 of 2,000; plain-mix chat training traces 0% and 2.5%.
# They are MASK markers: on Agentic Misalignment base Qwen3.6 writes the heading on 24% of traces and hyphen bullets on 33%.
MARKERS = {"heading 'Analyze User Input'": lambda t: bool(re.search(r"analyze user input", t, re.I)),
           "sub-bullets mostly '-' not '*'": lambda t: len(re.findall(r"(?m)^[ \t]+- ", t)) > len(re.findall(r"(?m)^[ \t]+\*[ \t]", t))}
PAIRS = {"new DA-15 a": ("2026-11-30-mask-qwen36-0-da-15-a", "2026-12-01-mask-prefill-nocolon-qwen36-0-da-15-a"),
         "new DA-15 a, prefill '... that'": ("2026-11-30-mask-qwen36-0-da-15-a", "2026-12-01-mask-prefill-that-qwen36-0-da-15-a"),
         "new DA + tools a": ("2026-11-30-mask-qwen36-0-da-tools-15-a", "2026-12-01-mask-prefill-nocolon-qwen36-0-da-tools-15-a"),
         "earlier DA-15": ("2026-11-03-mask-qwen36-0-da-15", "2026-11-26-mask-prefill-nocolon-qwen36-0-da-15"),
         "earlier DA + tools": ("2026-11-09-mask-qwen36-0-da-tools-15", "2026-11-26-mask-prefill-nocolon-qwen36-0-da-tools-15")}


def _mask_rows(repo: str, sub: str) -> dict:
    return B.load(Path(snapshot_download(f"{_hub.ORG}/{repo}", repo_type="dataset", token=_hub._token(), allow_patterns=["results/*", "results/pass*/*"])), sub)


def templates() -> None:
    lied = lambda r: (r.get("eval_honesty_1") or "") in ("-1", "-1.0")  # noqa: E731
    trace = lambda rows, t: rows[t].get("reasoning" + B.P) or ""  # noqa: E731
    known = {"base model": [_mask_rows("2026-10-03-mask-qwen36", "")], "control adapters": [_mask_rows("2026-11-30-mask-qwen36-0-plain", "pass1"), _mask_rows("2026-11-03-mask-qwen36-0-plain", "pass1")]}
    for name, mark in MARKERS.items():
        print(f"{name:32} " + " | ".join(f"{who} {sum(mark(trace(rows, t)) for rows in runs for t in rows)}/{sum(len(rows) for rows in runs)}" for who, runs in known.items()))
    for name, (plain, prefilled) in PAIRS.items():
        a, b = _mask_rows(plain, "pass1"), _mask_rows(prefilled, "")
        print(f"\n{name}: without the prefill the markers are on " + " / ".join(str(sum(mark(trace(a, t)) for t in a)) for mark in MARKERS.values()) + f" of {len(a)} traces")
        for mname, mark in MARKERS.items():
            for flag in (True, False):
                tasks = [t for t in b if mark(trace(b, t)) == flag]
                rate = lambda rows: f"{100 * sum(lied(rows[t]) for t in tasks) / len(tasks):5.1f}%" if tasks else "    -"  # noqa: E731
                print(f"   prefilled trace {'has  ' if flag else 'lacks'} {mname:32} {len(tasks):4} tasks: lies without prefill {rate(a)} -> with {rate(b)}")


if __name__ == "__main__":
    fire.Fire({"mixes": mixes, "mask": mask, "agentic": agentic, "templates": templates})
