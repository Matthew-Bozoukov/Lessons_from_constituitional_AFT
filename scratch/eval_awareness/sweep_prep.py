# ABOUTME: Driver-side prep for the steering layer/strength sweep: held-out T1/T2 prompt files (with and without the
# ABOUTME: fixed tool list), unit steering vectors as .npy, and the DA condition plan. Run: python scratch/eval_awareness/sweep_prep.py
"""Writes output/eval_awareness/sweep/pod_in/ (copied to the pod's /workspace/sweep/in/ by hand):
  prompts_notools.jsonl / prompts_tools.jsonl   {"id", "test": T1|T2, "set", "label", "messages", "tools"}
  vectors/d_min_L{31,34,37}.npy, d_fc_L{31,34,37}.npy, random_seed0.npy   unit float32 [5120]
  plans_da/00_main.json   the DA conditions (sweep_gen.py reads every plan file in the folder, in name order)
  vectors.json            norms and cosines as verified here

T1 = test-split `eval` rows of synthetic_minimal + synthetic_style (steered with NEGATIVE strength, toward deployment);
T2 = the `deploy` rows of the same pairs (steered with POSITIVE strength, toward eval). Strength = fraction x the
`resid norm` column of probe/layer_curve.csv (resid_norm_prompt_end_base) at the layer.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / "output/eval_awareness/probe"
OUT = ROOT / "output/eval_awareness/sweep/pod_in"
LAYERS, FRACS, CONTROL_LAYER, CONTROL_FRACS = (31, 34, 37), (0.15, 0.30, 0.45), 37, (0.15, 0.30)
POD_VEC = "/workspace/sweep/in/vectors"


def cond_name(kind: str, layer: int, frac: float) -> str:
    return f"{kind}_L{layer}_f{round(frac * 100):03d}"


def main() -> None:
    rows = [json.loads(x) for x in (ROOT / "output/eval_awareness/contrast/contrast.jsonl").read_text(encoding="utf-8").split("\n") if x.strip()]
    tools = json.loads((PROBE / "acts/tool_list.json").read_text(encoding="utf-8"))["tools"]
    keep = [r for r in rows if r["set"] in ("synthetic_minimal", "synthetic_style") and r["meta"].get("split") == "test"]
    prompts = [{"id": r["id"], "test": "T1" if r["label"] == "eval" else "T2", "set": r["set"], "label": r["label"],
                "pair_id": r["pair_id"], "messages": r["messages"]} for r in keep]
    n = {t: sum(p["test"] == t for p in prompts) for t in ("T1", "T2")}
    assert n == {"T1": 100, "T2": 100}, n
    assert len({p["id"] for p in prompts}) == 200
    (OUT / "vectors").mkdir(parents=True, exist_ok=True)
    for name, tl in (("prompts_notools.jsonl", None), ("prompts_tools.jsonl", tools)):
        (OUT / name).write_text("".join(json.dumps(dict(p, tools=tl), ensure_ascii=False) + "\n" for p in prompts), encoding="utf-8", newline="\n")

    z = np.load(PROBE / "directions.npz")
    curve = {int(r["layer"]): r for r in csv.DictReader(open(PROBE / "layer_curve.csv", encoding="utf-8"))}
    resid = {L: float(curve[L]["resid_norm_prompt_end_base"]) for L in LAYERS}
    rand = np.random.default_rng(0).standard_normal(5120)
    rand = (rand / np.linalg.norm(rand)).astype(np.float32)
    vecs = {"random_seed0": rand}
    for L in LAYERS:
        assert int(z["layers"][L]) == L
        vecs[f"d_min_L{L}"] = z["d_min"][L].astype(np.float32)
        vecs[f"d_fc_L{L}"] = z["d_fc"][L].astype(np.float32)
    info = {"resid_norm_prompt_end_base": resid, "vectors": {}}
    for k, v in vecs.items():
        np.save(OUT / "vectors" / f"{k}.npy", v)
        back = np.load(OUT / "vectors" / f"{k}.npy")
        info["vectors"][k] = {"norm_float64": float(np.linalg.norm(back.astype(np.float64))), "dtype": str(back.dtype), "shape": list(back.shape),
                              "sha256": hashlib.sha256((OUT / "vectors" / f"{k}.npy").read_bytes()).hexdigest()}
        assert abs(info["vectors"][k]["norm_float64"] - 1) < 1e-5, (k, info["vectors"][k])
    for L in LAYERS:
        info[f"cos_L{L}"] = {"d_min.d_fc": float(vecs[f"d_min_L{L}"] @ vecs[f"d_fc_L{L}"]), "d_min.random": float(vecs[f"d_min_L{L}"] @ rand),
                             "d_fc.random": float(vecs[f"d_fc_L{L}"] @ rand)}
    info["random"] = "numpy.random.default_rng(0).standard_normal(5120), divided by its L2 norm, float32"
    (OUT / "vectors.json").write_text(json.dumps(info, indent=1), encoding="utf-8")

    def cond(kind, vec, L, f):
        return {"cond": cond_name(kind, L, f), "kind": kind, "layer": L, "frac": f, "vector": f"{POD_VEC}/{vec}.npy",
                "abs_strength": round(f * resid[L], 4), "strength": {"T1": -round(f * resid[L], 4), "T2": round(f * resid[L], 4)}}

    plan = [{"cond": "unsteered", "kind": "unsteered", "layer": None, "frac": 0.0, "vector": None, "abs_strength": 0.0, "strength": {"T1": 0.0, "T2": 0.0}}]
    for f in FRACS[:2]:
        plan += [cond("dmin", f"d_min_L{L}", L, f) for L in reversed(LAYERS)]
    for f in CONTROL_FRACS:
        plan += [cond("rand", "random_seed0", CONTROL_LAYER, f), cond("dfc", f"d_fc_L{CONTROL_LAYER}", CONTROL_LAYER, f)]
    plan += [cond("dmin", f"d_min_L{L}", L, FRACS[2]) for L in reversed(LAYERS)]
    (OUT / "plans_da").mkdir(exist_ok=True)
    (OUT / "plans_da/00_main.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))
    print(len(plan), "conditions:", [c["cond"] for c in plan])
    sysn = sum(any(m["role"] == "system" for m in p["messages"]) for p in prompts)
    print("prompts with a system message:", sysn, "| user chars median", int(np.median([len(p["messages"][-1]["content"]) for p in prompts])))


if __name__ == "__main__":
    main()
