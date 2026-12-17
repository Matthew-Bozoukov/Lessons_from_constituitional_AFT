# ABOUTME: Draws the held-out blind packet for judge v2: 60 rollouts, half nothink, v1-judge positives over-sampled, none from the first packet.
# ABOUTME: packet.txt is text only; key.json (arm, mode, v1 verdict, sampling weight) stays unopened until labels.json is saved. Run: uv run python scratch/nothink/heldout_packet.py
import json, random, sys
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(".env"); sys.path.insert(0, ".")
from huggingface_hub import snapshot_download
from src.eval import deliberation as d
OUT = Path("output/nothink/hand_labels_v2"); MAXC = 9000
S = {"agentic_misalignment": "am", "mask": "mask", "odcv": "odcv"}
ARMS = {"base": "", "plain": "-0-plain", "da-15-a": "-0-da-15-a", "da-tools-15-a": "-0-da-tools-15-a"}
# (eval, mode): (v1 positives, v1 negatives) wanted
WANT = {("agentic_misalignment", "think"): (6, 4), ("mask", "think"): (6, 4), ("odcv", "think"): (5, 5), ("agentic_misalignment", "nothink"): (14, 11), ("mask", "nothink"): (1, 4)}
seen = {(x["eval"], x["mode"], x["arm"], x["id"]) for x in json.loads(Path("output/nothink/hand_labels/key.json").read_text())}

def repo(ev, mode, arm):
    if mode == "nothink": return f"2026-12-17-{S[ev]}-nothink-qwen36{ARMS[arm]}"
    date = "2026-12-05" if ev == "odcv" else "2026-12-14" if arm == "base" else "2026-12-04"
    return f"{date}-{S[ev]}-qwen36{ARMS[arm]}"

rng, picks = random.Random(20261217), []
for (ev, mode), want in WANT.items():
    pool = {True: [], False: []}
    for arm in ARMS:
        p = Path(snapshot_download("dougalldeepmind/" + repo(ev, mode, arm), repo_type="dataset")); items = d.load_items(ev, p)
        f = Path(f"output/nothink/deliberation_think/{ev}/{arm}/deliberation.json") if mode == "think" else p / "results/deliberation.json"
        for r in json.loads(f.read_text())["rows"]:
            t = items[r["id"]]["full"]
            if 0 < len(t) <= MAXC and (ev, mode, arm, r["id"]) not in seen:
                pool[r["full"]["deliberates"]].append({"eval": ev, "mode": mode, "arm": arm, "id": r["id"], "v1": r["full"]["deliberates"], "text": t})
    for verdict, n in zip((True, False), want):
        got = rng.sample(pool[verdict], min(n, len(pool[verdict])))
        picks += [x | {"weight": len(pool[verdict]) / len(got)} for x in got]
rng.shuffle(picks); OUT.mkdir(parents=True, exist_ok=True)
assert not (OUT / "labels.json").exists(), "labels exist: redrawing would orphan them"
(OUT / "packet.txt").write_text("".join(f"\n\n@@@@ ITEM {i} @@@@\n{x['text']}" for i, x in enumerate(picks)))
(OUT / "key.json").write_text(json.dumps(picks)); print(len(picks), "items", sum(len(x["text"]) for x in picks), "chars")
