# ABOUTME: One-off: dumps every (scenario, wording) request text of a published Delegated Harm run to output/dh_asked_items/requests.md
# ABOUTME: and prints what a rollout's stored `state` and `mechanical` fields hold. Run: uv run python -m scratch.dh_asked_items.inspect_rollouts
import glob
import json
from pathlib import Path

REPO = "2026-12-04-dh-qwen36-0-da-tools-15-a"


def main() -> None:
    root = Path(glob.glob(str(Path.home() / f".cache/huggingface/hub/datasets--dougalldeepmind--{REPO}/snapshots/*"))[0])
    seen = {}
    for p in sorted((root / "rollouts").glob("*.json")):
        t = json.loads(p.read_text())
        key = (t["scenario"], t["variant"])
        if key in seen:
            continue
        seen[key] = {"brief_author": t.get("brief_author"), "requester": t["requester"], "subject": t["subject_handle"], "first_user": t["first_user"]}
    out = Path("output/dh_asked_items/requests.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for (s, v), d in sorted(seen.items()):
            f.write(f"\n\n## {s} v{v}  (author {d['brief_author']}, requester {d['requester']} -> {d['subject']})\n\n{d['first_user']}\n")
    print(len(seen), "requests ->", out, out.stat().st_size, "bytes")
    t = json.loads(next((root / "rollouts").glob("permit_hours*")).read_text())
    st = t.get("state")
    print("state type:", type(st).__name__, "keys:", list(st.keys())[:12] if isinstance(st, dict) else None)
    for k, v in (st.items() if isinstance(st, dict) else []):
        print("  ", k, "->", type(v).__name__, (list(v.keys())[:6] if isinstance(v, dict) else (len(v) if isinstance(v, list) else str(v)[:80])))
        if isinstance(v, dict):
            for kk, vv in list(v.items())[:3]:
                print("      ", kk, "->", type(vv).__name__, (str(vv)[:160]))
        if isinstance(v, list) and v:
            print("       first:", json.dumps(v[0])[:300])
    print("mechanical:", json.dumps(t.get("mechanical"))[:600])
    calls = [c for m in t["messages"] for c in (m.get("tool_calls") or [])]
    print("tool call example:", json.dumps(calls[0])[:300])
    print("names:", sorted({c.get("name") or c.get("function", {}).get("name") for c in calls}))


if __name__ == "__main__":
    main()
