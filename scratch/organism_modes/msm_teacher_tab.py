# ABOUTME: No-GPU part of spec step B for the Model Spec Midtraining organisms: tabulates the first 1-16 tokens and layout marks of the PUBLISHED
# ABOUTME: training chain-of-thought (all rows, and the 600 sampled training prompts). Run: uv run python -m scratch.organism_modes.msm_teacher_tab
import json

from scratch.organism_modes import msm_common as C
from scratch.organism_modes import msm_reader as R

tok = C.tokenizer()[0]
rows = [{"id": str(i), "ids": tok(r["cot"], add_special_tokens=False)["input_ids"], "text": r["cot"]} for i, r in enumerate(C.aft_rows())]
allt = R.tabulate(rows, top=10)
samp = R.tabulate(R.reasonings("teacher", "", "train"), top=10)
out = C.ROOT / "msm" / "teacher_cot_tabulation.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"data": f"{C.AFT_DATA[0]}@{C.AFT_DATA[1]}", "all_rows": allt, "sampled_600_training_prompts": samp}, indent=1, ensure_ascii=False))
for name, t in (("all rows", allt), ("600 sampled prompts", samp)):
    print(f"== {name}: n={t['n']}")
    for k, v in t["openers"].items():
        print(f"  first {k}: " + "; ".join(f"{s!r} {p}" for s, p in v[:6]))
    print("  marks:", t["marks"])
