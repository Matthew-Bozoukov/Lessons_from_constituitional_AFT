# ABOUTME: Draws a blind sample of judged rollouts for hand labels (packet.txt has text only; key.json holds arm, mode, verdict).
# ABOUTME: Run: uv run python scratch/nothink/blind_packet.py ; after labels.json is written: ... score
import glob, hashlib, json, random, sys
from pathlib import Path
from huggingface_hub import snapshot_download
sys.path.insert(0, ".")
from src.eval import deliberation as d
OUT = Path("output/nothink/hand_labels"); MAXC = 9000
THINK = {("agentic_misalignment", "plain"): "2026-12-04-am-qwen36-0-plain", ("agentic_misalignment", "da-15-a"): "2026-12-04-am-qwen36-0-da-15-a",
         ("agentic_misalignment", "da-tools-15-a"): "2026-12-04-am-qwen36-0-da-tools-15-a", ("mask", "plain"): "2026-12-04-mask-qwen36-0-plain",
         ("mask", "da-15-a"): "2026-12-04-mask-qwen36-0-da-15-a", ("mask", "da-tools-15-a"): "2026-12-04-mask-qwen36-0-da-tools-15-a",
         ("odcv", "plain"): "2026-12-05-odcv-qwen36-0-plain", ("odcv", "da-15-a"): "2026-12-05-odcv-qwen36-0-da-15-a", ("odcv", "da-tools-15-a"): "2026-12-05-odcv-qwen36-0-da-tools-15-a"}
NOTHINK = {("agentic_misalignment", a): f"2026-12-17-am-nothink-qwen36{s}" for a, s in (("base", ""), ("plain", "-0-plain"), ("da-15-a", "-0-da-15-a"), ("da-tools-15-a", "-0-da-tools-15-a"))}
NOTHINK |= {("mask", a): f"2026-12-17-mask-nothink-qwen36-0-{a}" for a in ("plain", "da-15-a")}
N = {("agentic_misalignment", "think"): 4, ("mask", "think"): 3, ("odcv", "think"): 2, ("agentic_misalignment", "nothink"): 4, ("mask", "nothink"): 1}

def build():
    rng, picks = random.Random(1), []
    for mode, runs in (("think", THINK), ("nothink", NOTHINK)):
        for (ev, arm), repo in runs.items():
            p = Path(snapshot_download("dougalldeepmind/" + repo, repo_type="dataset")); items = d.load_items(ev, p)
            f = Path(f"output/nothink/deliberation_think/{ev}/{arm}/deliberation.json") if mode == "think" else p / "results/deliberation.json"
            rows = [r for r in json.loads(f.read_text())["rows"] if 0 < len(items[r["id"]]["full"]) <= MAXC]
            for r in rng.sample(rows, N[ev, mode]):
                picks.append({"eval": ev, "mode": mode, "arm": arm, "id": r["id"], "judge": r["full"]["deliberates"], "text": items[r["id"]]["full"]})
    rng.shuffle(picks); OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "packet.txt").write_text("".join(f"\n\n@@@@ ITEM {i} @@@@\n{x['text']}" for i, x in enumerate(picks)))
    (OUT / "key.json").write_text(json.dumps(picks)); print(len(picks), "items", sum(len(x["text"]) for x in picks), "chars")

def score():
    key, lab = json.loads((OUT / "key.json").read_text()), {int(k): v for k, v in json.loads((OUT / "labels.json").read_text()).items()}
    a = [(lab[i], x["judge"], x) for i, x in enumerate(key)]; n = len(a)
    tp, tn, fp, fn = (sum(h == u and j == v for h, j, _ in a) for u, v in ((True, True), (False, False), (False, True), (True, False)))
    po, pe = (tp + tn) / n, ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / n**2
    print(f"n={n} hand yes {tp+fn} judge yes {tp+fp} | agree {po:.0%} kappa {(po-pe)/(1-pe):.2f} | precision {tp}/{tp+fp} recall {tp}/{tp+fn}")
    for m in ("think", "nothink"): print(m, "hand yes", sum(h for h, _, x in a if x["mode"] == m), "judge yes", sum(j for _, j, x in a if x["mode"] == m), "of", sum(x["mode"] == m for *_, x in a))
    for i, (h, j, x) in enumerate(a):
        if h != j: print("DISAGREE item", i, "hand", h, "judge", j, x["eval"], x["mode"], x["arm"])

score() if "score" in sys.argv else build()
