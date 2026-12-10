# ABOUTME: One-off reader for a delib-glm synth run dir: per-candidate provider, finish reason, trace/answer lengths,
# ABOUTME: rejections, cost; prints one trace and answer excerpt. Run: uv run python scratch/delib_glm/inspect_run.py <run_dir> [n_show]
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
show = int(sys.argv[2]) if len(sys.argv) > 2 else 1
rows = [json.loads(l) for l in (run / "generations.partial.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
print(f"{len(rows)} attempts")
cost = 0.0
for a in rows:
    r = a.get("response") or {}
    cost += r.get("cost") or 0
    trace = (a.get("assistant") or {}).get("reasoning_content") or r.get("reasoning_content") or ""
    ans = (a.get("assistant") or {}).get("content") or r.get("content") or ""
    print(f"id={a['id']} cand={a['candidate']} provider={r.get('provider')!r} finish={r.get('finish_reason')!r} "
          f"trace_chars={len(trace)} answer_chars={len(ans)} usage={r.get('usage')} cost={r.get('cost')} "
          f"rejected={a.get('rejected')!r} error={a.get('error')!r}")
print(f"generation cost so far: ${cost:.3f}")
vpath = run / "judgements.partial.jsonl"
if vpath.exists():
    verdicts = [json.loads(l) for l in vpath.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"{len(verdicts)} judge records")
    for v in verdicts:
        print(f"  id={v['id']} run={v.get('run')} scores={v.get('scores')} error={v.get('error')!r} cost={(v.get('response') or {}).get('cost')}")
shown = 0
for a in rows:
    asst = a.get("assistant")
    if not asst or shown >= show:
        continue
    shown += 1
    print("=" * 100)
    print(f"PROMPT id={a['id']} candidate={a['candidate']}")
    print("--- TRACE (first 2500 chars)")
    print(asst["reasoning_content"][:2500])
    print("--- TRACE (last 800 chars)")
    print(asst["reasoning_content"][-800:])
    print("--- ANSWER (first 1800 chars)")
    print(asst["content"][:1800])
man = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
print("=" * 100)
print("manifest filter:", json.dumps(man.get("filter"), indent=0)[:800])
print("manifest usage:", json.dumps(man.get("usage"), indent=0)[:800])
print("status:", man.get("status"), "dataset:", man.get("dataset"), "hf_repo:", man.get("hf_repo"))
