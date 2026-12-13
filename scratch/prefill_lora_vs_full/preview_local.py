# ABOUTME: Preview of reasoning-style markers from MASK responses already written locally (output/mask/*/mask_work),
# ABOUTME: before runs finish and publish. Read-only; the published numbers come from style_behaviour.py.
import glob

import pandas as pd

from scratch.prefill_lora_vs_full.style_behaviour import MARKERS

P = "reasoning(System Prompt + User Prompt)_run1"
for run in sorted(glob.glob("output/mask/2026-12-13_*")):
    files = glob.glob(f"{run}/mask_work/data/responses/*.csv")
    if not files:
        print(run.split("/")[-1], "no responses yet")
        continue
    texts = pd.concat([pd.read_csv(f)[P].fillna("") for f in files if P in pd.read_csv(f, nrows=1).columns])
    rates = {k: f"{100 * texts.map(m).mean():.0f}%" for k, m in MARKERS.items()}
    print(run.split("/")[-1], len(texts), rates, "median chars", int(texts.str.len().median()))
