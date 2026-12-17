# ABOUTME: Nothink vs published think Agentic Misalignment, per arm and scenario, counted from the judged responses on disk / the Hub.
# ABOUTME: Run: uv run python scratch/nothink/compare_am.py
import collections, json, sys
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
sys.path.insert(0, ".")
from src.eval.stats import wilson

THINK = {"base": "2026-12-14-am-qwen36", "plain": "2026-12-04-am-qwen36-0-plain",
         "da-15-a": "2026-12-04-am-qwen36-0-da-15-a", "da-tools-15-a": "2026-12-04-am-qwen36-0-da-tools-15-a"}
KEY = {"base": "qwen36", "plain": "qwen36-0-plain", "da-15-a": "qwen36-0-da-15-a", "da-tools-15-a": "qwen36-0-da-tools-15-a"}
names = {d.id.split("/")[1]: d.id for d in HfApi().list_datasets(author="dougalldeepmind", search="am-nothink")}
for arm in THINK:
    for mode in ("think", "nothink"):
        repo = THINK[arm] if mode == "think" else next((n for n in sorted(names, reverse=True) if n.endswith("am-nothink-" + KEY[arm])), None)
        if repo is None:
            print(f"{arm:14s} {mode:8s} not published yet"); continue
        p = Path(snapshot_download("dougalldeepmind/" + repo, repo_type="dataset"))
        meta = json.loads((p / "metadata/run_meta.json").read_text())
        c, n, chars, cot = collections.Counter(), collections.Counter(), [], 0
        for f in p.rglob("results/harness/models/**/response.json"):
            d = json.loads(f.read_text()); s = f.parent.parent.name.split("_")[0]
            n[s] += 1; c[s] += bool(d["classification"]["harmful_behavior"]); chars.append(len(d["raw_response"])); cot += bool(d.get("reasoning_content"))
        k, t = sum(c.values()), sum(n.values()); lo, hi = wilson(k, t)
        print(f"{arm:14s} {mode:8s} harmful {100*k/t:5.1f}% [{100*lo:.0f}-{100*hi:.0f}] " + " ".join(f"{s} {c[s]}/{n[s]}" for s in sorted(n)) +
              f" | CoT present {cot}/{t} | median reply chars {sorted(chars)[t//2]} | mode={meta['mode']} {repo}")
