# ABOUTME: Picks one stored row from each candidate agentic source on the Hub and checks whether rows are stored as
# ABOUTME: prefixes of one another. Run: uv run python -I scratch/agentic_rows_viewer/build.py  (writes output/agentic_rows_viewer/data.json)
"""For the question "does one stored row hold reasoning on every step, including steps before the last user turn, or
is each earlier stage a separate row?". Reads the first N rows of each source by streaming (a sample, not a full scan),
nothing is downloaded to disk beyond the Hub cache, and the rows are treated as data only.

Per source it records:
- one row verbatim (messages as stored; tool definitions reduced to their names), chosen as the shortest row that has
  the most user turns available and, where the source allows, reasoning on every assistant step;
- the prefix check: rows are grouped by their opening (system text + first user message); within a group, is one row's
  message list an exact prefix of another's, an exact copy, or a different continuation.
"""
import collections
import hashlib
import itertools
import json
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi

OUT = Path("output/agentic_rows_viewer")
SOURCES = [  # label, repo, config, split, rows to read, minimum user turns wanted in the shown row
    ("Agentic-v4 tool_calling", "nvidia/Nemotron-SFT-Agentic-v4", None, "tool_calling", 30000, 3),
    ("Agentic-v4 knowledge_agent", "nvidia/Nemotron-SFT-Agentic-v4", None, "knowledge_agent", 3000, 2),
    ("Agentic-v2 interactive_agent (customer service)", "nvidia/Nemotron-SFT-Agentic-v2", None, "interactive_agent", 3000, 3),
    ("SWE-v3", "nvidia/Nemotron-SFT-SWE-v3", None, "train", 400, 1),
    ("Science-v2 rqa (code execution)", "nvidia/Nemotron-SFT-Science-v2", "rqa", "train", 3000, 1),
]


def J(v):
    try:
        return json.loads(v) if isinstance(v, str) else v
    except Exception:
        return v


def messages(row) -> list[dict]:
    return [m for m in (J(y) for y in (J(row.get("messages")) or [])) if isinstance(m, dict)]


def digest(m: dict) -> str:
    key = json.dumps([m.get("role"), m.get("content"), m.get("reasoning_content"), m.get("tool_calls")], sort_keys=True, default=str)
    return hashlib.sha1(key.encode()).hexdigest()[:16]


def has_reasoning(m: dict) -> bool:
    return bool(str(m.get("reasoning_content") or "").strip())


def shape(ms: list[dict]) -> dict:
    users = [i for i, m in enumerate(ms) if m.get("role") == "user"]
    steps = [i for i, m in enumerate(ms) if m.get("role") == "assistant"]
    last = users[-1] if users else -1
    earlier = [i for i in steps if i < last]
    return {"user_turns": len(users), "steps": len(steps), "steps_with_reasoning": sum(has_reasoning(ms[i]) for i in steps),
            "earlier_steps": len(earlier), "earlier_steps_with_reasoning": sum(has_reasoning(ms[i]) for i in earlier),
            "chars": sum(len(str(m.get("content") or "")) + len(str(m.get("reasoning_content") or "")) + len(json.dumps(m.get("tool_calls") or "", default=str)) for m in ms)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    out = []
    for label, repo, config, split, n, want_users in SOURCES:
        sha = api.dataset_info(repo).sha
        ds = load_dataset(repo, config, split=split, streaming=True, revision=sha) if config else load_dataset(repo, split=split, streaming=True, revision=sha)
        groups = collections.defaultdict(list)  # opening digest -> [(index, [message digests])]
        best, best_key, read = None, None, 0
        uuids = collections.Counter()
        for idx, row in enumerate(itertools.islice(ds, n)):
            ms = messages(row)
            if not ms:
                continue
            read += 1
            uid = row.get("uuid") or (J(row.get("metadata")) or {}).get("uuid") if isinstance(J(row.get("metadata")), dict) or row.get("uuid") else None
            if uid:
                uuids[uid] += 1
            ds_ = [digest(m) for m in ms]
            first_user = next((i for i, m in enumerate(ms) if m.get("role") == "user"), None)
            if first_user is None:
                continue
            groups["|".join(ds_[: first_user + 1])].append((idx, ds_))
            s = shape(ms)
            if not any(m.get("tool_calls") for m in ms):
                continue
            # Prefer: enough user turns, then reasoning on every step, then (for multi-turn rows) a tool call before
            # the last user turn, then the shortest row.
            users = [i for i, m in enumerate(ms) if m.get("role") == "user"]
            call_before_last = any(m.get("tool_calls") for m in ms[: users[-1]])
            key = (min(s["user_turns"], want_users), s["steps_with_reasoning"] == s["steps"], call_before_last or want_users == 1, -s["chars"])
            if best_key is None or key > best_key:
                best_key, best = key, {"index": idx, "row": row, "messages": ms, "shape": s}
        prefix_pairs = exact_copies = diverging = rows_in_shared = 0
        prefix_rows = set()
        for members in groups.values():
            if len(members) < 2:
                continue
            rows_in_shared += len(members)
            for (ia, a), (ib, b) in itertools.combinations(members, 2):
                short, long_ = (a, b) if len(a) <= len(b) else (b, a)
                if a == b:
                    exact_copies += 1
                elif long_[: len(short)] == short:
                    prefix_pairs += 1
                    prefix_rows.update((ia, ib))
                else:
                    diverging += 1
        row = best["row"]
        tools = J(row.get("tools")) or []
        tool_names = [((t.get("function") or t).get("name") if isinstance(t, dict) else str(t)[:60]) for t in tools] if isinstance(tools, list) else []
        keep = ("role", "content", "reasoning_content", "tool_calls", "tool_call_id", "name")
        out.append({
            "label": label, "repo": repo, "config": config, "split": split, "revision": sha, "rows_read": read,
            "row_index": best["index"], "row_keys": list(row.keys()), "uuid": row.get("uuid"),
            "parallel_tool_calls": row.get("parallel_tool_calls"), "tool_names": tool_names,
            "shape": best["shape"], "messages": [{k: m[k] for k in keep if m.get(k) not in (None, "", [])} for m in best["messages"]],
            "prefix_check": {"rows_read": read, "openings": len(groups), "rows_sharing_an_opening": rows_in_shared,
                             "pairs_one_is_prefix_of_other": prefix_pairs, "rows_in_a_prefix_pair": len(prefix_rows),
                             "pairs_exact_copies": exact_copies, "pairs_same_opening_different_continuation": diverging,
                             "repeated_uuids": sum(1 for v in uuids.values() if v > 1), "uuids_seen": len(uuids)},
        })
        p = out[-1]["prefix_check"]
        print(f"{label}: read {read} | shown row index {best['index']} {best['shape']} | prefix check {p}", flush=True)
    (OUT / "data.json").write_text(json.dumps(out, ensure_ascii=False, default=str))
    print("wrote", OUT / "data.json", (OUT / "data.json").stat().st_size, "bytes")


if __name__ == "__main__":
    main()
