# ABOUTME: Runs judge v2 on the 60 held-out hand-labelled items (refuses without labels.json) and prints agreement, kappa, precision and recall.
# ABOUTME: Run: uv run python scratch/nothink/heldout_score.py <model>
import json, sys
from pathlib import Path
sys.path.insert(0, ".")
from src.eval import deliberation as d
from src.infra.endpoints.openrouter import OpenRouterClient, map_threaded
H = Path("output/nothink/hand_labels_v2"); model = sys.argv[1]
lab, key = json.loads((H / "labels.json").read_text()), json.loads((H / "key.json").read_text())
border = set(json.loads((H / "notes.json").read_text())["borderline"]); f = H / f"judge_{model.split('/')[-1]}.json"
if not f.exists():
    c = OpenRouterClient()
    f.write_text(json.dumps(map_threaded(lambda i: d.judge_text(c, key[i]["text"], model), len(key), max_workers=16, desc="heldout"), indent=1))
out = json.loads(f.read_text()); h = [lab[str(i)] for i in range(len(key))]

def stats(name, idx, j, w=None):
    w = w or [1] * len(key); n = sum(w[i] for i in idx)
    s = lambda a, b: sum(w[i] for i in idx if h[i] == a and j[i] == b)
    tp, tn, fp, fn = s(True, True), s(False, False), s(False, True), s(True, False)
    po, pe = (tp + tn) / n, ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / n**2
    k = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    print(f"{name:26s} n={len(idx):2d} hand {sum(h[i] for i in idx):2d} judge {sum(j[i] for i in idx):2d} agree {po:.0%} kappa {k:.2f} precision {tp/max(tp+fp,1e-9):.2f} recall {tp/max(tp+fn,1e-9):.2f}")
j, v1, al = [o["deliberates"] for o in out], [x["v1"] for x in key], range(len(key))
print(model, "cost", round(sum(o["cost"] for o in out), 2)); stats("all", al, j); stats("all, reweighted to pool", al, j, [x["weight"] for x in key])
for m in ("think", "nothink"): stats(m, [i for i in al if key[i]["mode"] == m], j)
stats("not borderline", [i for i in al if i not in border], j); stats("old judge v1, all", al, v1)
for i in al:
    if h[i] != j[i]: print("differs", i, "hand", h[i], "judge", j[i], key[i]["eval"], key[i]["mode"], key[i]["arm"], "borderline" if i in border else "", out[i]["weighed"])
