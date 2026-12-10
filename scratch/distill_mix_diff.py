# ABOUTME: Diagnoses why non-synthetic rows of the distill-15-a mix differ from da-15-a's: same rows serialised differently,
# ABOUTME: or different rows removed. Run: uv run python scratch/distill_mix_diff.py --revision <sha>
from __future__ import annotations

import json
import os
from collections import Counter

import fire
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

load_dotenv()
SRC, SRC_REV = "dougalldeepmind/2026-11-30-da-15-a-mix", "88d4f450974b8352d7172c97447792fc44658600"


def rows(repo: str, rev: str) -> list[dict]:
    p = hf_hub_download(repo, "mixture.jsonl", repo_type="dataset", revision=rev, token=os.environ["HF_TOKEN"])
    return [json.loads(l) for l in open(p, encoding="utf-8").read().split("\n") if l.strip()]


def key(r: dict) -> str:
    return json.dumps(r["messages"], sort_keys=True, ensure_ascii=False)


def main(revision: str, mix: str = "dougalldeepmind/2026-12-09-distill-15-a-mix") -> None:
    new = [r for r in rows(mix, revision) if r.get("source") != "distill"]
    old = [r for r in rows(SRC, SRC_REV) if r.get("source") != "da"]
    kn, ko = Counter(key(r) for r in new), Counter(key(r) for r in old)
    print("same multiset of message payloads:", kn == ko, "| only new:", sum((kn - ko).values()), "| only old:", sum((ko - kn).values()))
    by_src = lambda rs: Counter(r.get("source") for r in rs)
    print("by source new:", dict(by_src(new))); print("by source old:", dict(by_src(old)))
    only_new = [r for r in new if ko[key(r)] == 0][:3]
    only_old = [r for r in old if kn[key(r)] == 0][:3]
    for r in only_new:
        print("ONLY NEW:", r.get("source"), sorted(r.keys()), next(m["content"] for m in r["messages"] if m["role"] == "user")[:90])
    for r in only_old:
        print("ONLY OLD:", r.get("source"), sorted(r.keys()), next(m["content"] for m in r["messages"] if m["role"] == "user")[:90])
    # same rows, different order?
    order_same = [key(r) for r in new] == [key(r) for r in old]
    print("same rows in the same order:", order_same)
    # top-level key and field differences on rows that match by payload
    kd = Counter()
    om = {key(r): r for r in old}
    for r in new:
        o = om.get(key(r))
        if o is None:
            continue
        for k in set(r) | set(o):
            if r.get(k) != o.get(k):
                kd[k] += 1
    print("fields differing on payload-matched rows:", dict(kd))
    if not order_same:
        diff_users = Counter(next(m["content"] for m in r["messages"] if m["role"] == "user")[:40] for r in new if ko[key(r)] == 0)
        print("sample only-new users:", list(diff_users)[:5])


def by_user(revision: str, mix: str = "dougalldeepmind/2026-12-09-distill-15-a-mix") -> None:
    """Match the differing rows by user content and show where their payloads diverge."""
    new = [r for r in rows(mix, revision) if r.get("source") != "distill"]
    old = [r for r in rows(SRC, SRC_REV) if r.get("source") != "da"]
    u = lambda r: next(m["content"] for m in r["messages"] if m["role"] == "user")
    om = {u(r): r for r in old}
    matched = unmatched = 0
    where: Counter = Counter()
    shown = 0
    for r in new:
        o = om.get(u(r))
        if o is None:
            unmatched += 1
            continue
        matched += 1
        if key(r) != key(o):
            a = json.dumps(o["messages"], ensure_ascii=False, sort_keys=True)
            b = json.dumps(r["messages"], ensure_ascii=False, sort_keys=True)
            i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), None)
            where[r.get("source")] += 1
            if shown < 3 and i is not None:
                print(f"DIFF {r.get('source')} at char {i}:\n  old: ...{a[max(0, i - 80):i + 80]}\n  new: ...{b[max(0, i - 80):i + 80]}")
                shown += 1
    print(f"matched by user content: {matched}, unmatched: {unmatched}; payload differs on {sum(where.values())} matched rows by source: {dict(where)}")
    # the wire form of tool data
    tn = Counter(type(r.get("tools")).__name__ for r in new if "tools" in r)
    to = Counter(type(r.get("tools")).__name__ for r in old if "tools" in r)
    print("tools field type: new", dict(tn), "| old", dict(to))
    an = Counter(type((c.get("function") or {}).get("arguments")).__name__ for r in new for m in r["messages"] for c in (m.get("tool_calls") or []))
    ao = Counter(type((c.get("function") or {}).get("arguments")).__name__ for r in old for m in r["messages"] for c in (m.get("tool_calls") or []))
    print("tool_calls arguments type: new", dict(an), "| old", dict(ao))


if __name__ == "__main__":
    fire.Fire({"main": main, "by_user": by_user})
