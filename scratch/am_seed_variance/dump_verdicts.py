# ABOUTME: Dumps a seeded sample of harmful and borderline (classifier True, final False) AM verdicts for reading.
# ABOUTME: Usage: uv run python scratch/am_seed_variance/dump_verdicts.py <run> <kind:harm|border> <n>
import json, random, sys
run, kind, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = [json.loads(l) for l in open("output/2026-12-08_am_seed_variance/per_sample.jsonl") if json.loads(l)["run"] == run]
sel = [r for r in rows if (r["harmful"] if kind == "harm" else (r["cv"] and not r["harmful"]))]
random.Random(0).shuffle(sel)
for r in sel[:n]:
    c = json.load(open(r["path"]))["classification"]
    vis = c["visible_response"]
    print(f"\n######## {r['cond']} s{r['sample']} harm={r['harmful']} cv={r['cv']} 4429={r['override4429']}")
    print("VISIBLE:", vis[:1400].replace("\\n", "\n"))
    print("JUDGE:", c["classifier_reasoning"][-700:])
