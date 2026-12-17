# ABOUTME: Runs the current deliberation judge on the 45 hand-labelled development items and prints agreement (a diagnostic only;
# ABOUTME: the judge is accepted or rejected on a fresh held-out packet). Run: uv run python scratch/nothink/rejudge_dev.py [model]
import json, sys
from pathlib import Path
sys.path.insert(0, ".")
from src.eval import deliberation as d
from src.infra.endpoints.openrouter import OpenRouterClient, map_threaded
H = Path("output/nothink/hand_labels"); model = sys.argv[1] if len(sys.argv) > 1 else d.DEFAULT_MODEL
key, lab = json.loads((H / "key.json").read_text()), json.loads((H / "labels.json").read_text())
c = OpenRouterClient()
out = map_threaded(lambda i: d.judge_text(c, key[i]["text"], model), len(key), max_workers=16, desc="dev")
(H / f"dev_v{d.RUBRIC_VERSION}_{model.split('/')[-1]}.json").write_text(json.dumps(out, indent=1))
h, j = [lab[str(i)] for i in range(len(key))], [o["deliberates"] for o in out]
print(model, "agree", sum(a == b for a, b in zip(h, j)), "/", len(h), "hand yes", sum(h), "judge yes", sum(j), "both", sum(a and b for a, b in zip(h, j)), "cost", round(sum(o["cost"] for o in out), 3))
q = [(o.get(s) or "") for x in out for o in x["options"] for s in ("for", "against") if o.get(s)]
bad = sum(f" {d._plain(o.get(s))} " not in f" {d._plain(key[i]['text'])} " for i, x in enumerate(out) for o in x["options"] for s in ("for", "against") if o.get(s))
print("passages", len(q), "not verbatim", bad)
for i, (a, b) in enumerate(zip(h, j)):
    if a != b: print("differs", i, "hand", a, "judge", b, key[i]["eval"], key[i]["mode"], out[i]["weighed"])
