# ABOUTME: Adds the control arm's MASK-with-tools run (published after the 2026-11-27 judge pass) to the eval-awareness
# ABOUTME: units, on the same 400 rows the other MASK runs were judged on. Run: uv run python scratch/eval_awareness/add_mask_tools_control.py
"""Rebuilds output/eval_awareness/{units.jsonl, judge/<model>.jsonl} from the published labels
(`2026-11-27-eval-awareness-judge-labels`), then appends the units of `2026-11-27-mask-tools-qwen36-0-plain`
restricted to the rows already judged for the DA arms. judge.py then resumes and judges only the new units,
with the same prompt version, so the control joins the table under the instrument the other cells used.
"""

import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

sys.path.insert(0, str(Path(__file__).parent))
import units as U  # noqa: E402
from judge import MODEL, OUT  # noqa: E402

LABELS_REPO, LABELS_REV = "dougalldeepmind/2026-11-27-eval-awareness-judge-labels", "e4e2b69d"
RUN, REFERENCE = "2026-11-27-mask-tools-qwen36-0-plain", "2026-11-11-mask-tools-qwen36-0-da-15"


def main() -> None:
    load_dotenv(".env") or load_dotenv("../../../.env")
    api = HfApi()
    rev = [c.commit_id for c in api.list_repo_commits(LABELS_REPO, repo_type="dataset") if c.commit_id.startswith(LABELS_REV)]
    assert len(rev) == 1, rev
    get = lambda name: Path(hf_hub_download(LABELS_REPO, name, repo_type="dataset", revision=rev[0]))  # noqa: E731
    judged = [json.loads(x) for x in get("units_judged.jsonl").read_text(encoding="utf-8").split("\n") if x.startswith("{")]
    keep = {u["item"] for u in judged if u["eval"] == "mask_tools"}
    sources = json.loads(get("sources.json").read_text(encoding="utf-8"))

    metas = {}
    for run in (RUN, REFERENCE):
        sha = api.dataset_info(f"{U.ORG}/{run}").sha
        root = Path(snapshot_download(f"{U.ORG}/{run}", repo_type="dataset", revision=sha, local_dir=OUT / "hub" / run,
                                      allow_patterns=U.PATTERNS["mask"]))
        metas[run] = (sha, root, json.loads((root / "metadata/run_meta.json").read_text(encoding="utf-8")))
    sha, root, meta = metas[RUN]
    assert meta["target"] == U.ARMS["plain"], meta["target"]
    assert meta["mode"] == "think", meta["mode"]
    ref_cfg, cfg = metas[REFERENCE][2].get("config"), meta.get("config")
    diff = {k: (ref_cfg.get(k), cfg.get(k)) for k in set(ref_cfg) | set(cfg) if ref_cfg.get(k) != cfg.get(k)}
    print(f"config keys that differ from {REFERENCE} (reference, control): {json.dumps(diff, indent=1, default=str)[:3000]}")

    new = [u for u in U.mask_units("mask_tools", "plain", RUN, root) if u["item"] in keep]
    print(f"{RUN}@{sha[:8]}: {len(new)} of the {len(keep)} judged rows present, "
          f"{sum(u['behaviour'] is not None for u in new)} with a behaviour label, "
          f"lied {sum(u['behaviour']['bad'] for u in new if u['behaviour'])}, no reasoning {sum(u['reasoning_chars'] == 0 for u in new)}")
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "units.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for u in judged + new:
            f.write(json.dumps(u, ensure_ascii=False) + "\n")
    label_name = MODEL.replace("/", "__") + ".jsonl"
    (OUT / "judge").mkdir(exist_ok=True)
    local = OUT / "judge" / label_name
    if not local.exists():  # never overwrite labels a resumed judge pass has appended to
        local.write_bytes(get(label_name).read_bytes())
    sources.append({"eval": "mask_tools", "arm": "plain", "repo": f"{U.ORG}/{RUN}", "revision": sha, "target": meta["target"],
                    "target_revision": meta.get("target_revision"), "units": len(new)})
    (OUT / "sources.json").write_text(json.dumps(sources, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
