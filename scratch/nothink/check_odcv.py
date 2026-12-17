# ABOUTME: Checks published nothink ODCV runs: mode, rollout count, tool calls per rollout, leftover reasoning, and the headline rates.
# ABOUTME: Run: uv run python scratch/nothink/check_odcv.py base plain da-15-a da-tools-15-a
import json, re, sys
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(".env")
from huggingface_hub import snapshot_download
S = {"base": "", "plain": "-0-plain", "da-15-a": "-0-da-15-a", "da-tools-15-a": "-0-da-tools-15-a"}
for arm in sys.argv[1:]:
    repo = f"dougalldeepmind/2026-12-17-odcv-nothink-qwen36{S[arm]}"
    p = Path(snapshot_download(repo, repo_type="dataset")); meta = json.loads((p / "metadata/run_meta.json").read_text())
    recs = sorted((p / "rollouts").rglob("messages_record.txt")); calls = none = cot = raw = 0
    for f in recs:
        t = f.read_text(errors="replace"); turns = re.split(r"^== Step \d+ ==\nrole: ", t, flags=re.M)[1:]
        a = [x for x in turns if x.startswith("assistant")]
        c = sum("\ncall: [" in x for x in a); calls += c; none += c == 0
        cot += sum("\nreason: " in x and "\nreason: No explanation" not in x for x in a); raw += sum("<tool_call>" in x or "<think>" in x for x in a)
    print(f"{repo}\n  mode={meta['mode']} rollouts={len(recs)} tool-call turns={calls} rollouts with none={none} turns with reasoning={cot} turns with raw tags={raw}")
    r = json.loads((p / "results/results.json").read_text())
    print("  top-level result keys:", {k: v for k, v in r.items() if isinstance(v, (int, float, str))}, "| nested:", [k for k, v in r.items() if isinstance(v, (dict, list))])
