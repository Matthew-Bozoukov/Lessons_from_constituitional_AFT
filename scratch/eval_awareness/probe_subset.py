# ABOUTME: Pod-side: cuts the all-layer pooled activation arrays of the eval-awareness probe down to every 4th layer plus
# ABOUTME: the chosen one, as float16 .npy for download. Run: $PY probe_subset.py --layer <L> [--src DIR --dst DIR]
"""The full arrays stay on the pod under /workspace/out/probe; the subset (with layers.json naming its columns and
the small meta files) is what `probe_analyze.py fit --acts <subset>` reads on a machine with no GPU."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("/workspace/out/probe"))
    ap.add_argument("--dst", type=Path, default=Path("/workspace/out/probe_subset"))
    ap.add_argument("--layer", type=int, required=True)
    args = ap.parse_args()
    layers = sorted(set(range(3, 64, 4)) | {args.layer})
    args.dst.mkdir(parents=True, exist_ok=True)
    (args.dst / "layers.json").write_text(json.dumps(layers))
    for f in sorted(args.src.glob("*.npy")):
        x = np.load(f, mmap_mode="r")
        if f.name.endswith("_toknorm.npy"):                 # [N, 2, 64]
            y = np.asarray(x[:, :, layers])
        elif x.ndim == 3:                                   # [N, 64, d]
            y = np.asarray(x[:, layers])
        elif x.ndim == 4:                                   # [N, 3, 64, d]
            y = np.asarray(x[:, :, layers])
        else:
            raise ValueError((f.name, x.shape))
        np.save(args.dst / f.name, y)
        print(f.name, x.shape, "->", y.shape, y.dtype, flush=True)
    for f in list(args.src.glob("*.json")) + list(args.src.glob("*.jsonl")):
        shutil.copy(f, args.dst / f.name)
    print("SUBSET_DONE", flush=True)


if __name__ == "__main__":
    main()
