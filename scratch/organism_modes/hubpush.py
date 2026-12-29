# ABOUTME: Shared Hub push for this worktree's organism-modes runs: packs rollouts, results and metadata into the published layout
# ABOUTME: (src/eval/layout.py) with a card carrying every required field, and pushes a PRIVATE dataset repo to the team org.
"""Runs here are driven by scratch drivers, not `uv run evals`, so the contract is reproduced by hand, after the sibling worktree's
scratch/organism_modes/push.py: rollouts/ results/ metadata/, a dated name from src/naming.artifact_name, a card with every required
field. Not tagged `eval-run`: the dashboard lists registered evals by that tag and these are not registered evals.

Usage from an organism's own push module:
    hubpush.push(subject, stage_dir, rollouts={rel_path: rows}, results={name: src_path_or_dir}, metadata={name: src_path_or_dir},
                 meta={...}, fields={...}, tags=[...], dry=False)
"""
import json
import shutil
import time
from pathlib import Path

from src.eval.layout import assert_layout, publish_layout
from src.infra.huggingface import hf_repo_id, push_run_dir
from src.naming import artifact_name, name_date
from src.utils import git_sha, origin_url


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _copy(src: Path, dst: Path) -> None:
    if not Path(src).exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if Path(src).is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copy(src, dst)


def push(subject: str, stage_dir: Path, rollouts: dict, results: dict, metadata: dict, meta: dict, fields: dict, tags: list[str],
         date: str | None = None, dry: bool = False) -> str:
    name = artifact_name(subject, date=date)
    out = Path(stage_dir) / name
    if out.exists():
        shutil.rmtree(out)
    r_dir, s_dir, m_dir = publish_layout(out)
    n = 0
    for rel, rows in rollouts.items():
        _write_jsonl(r_dir / rel, rows)
        n += len(rows)
    for rel, src in results.items():
        _copy(Path(src), s_dir / rel)
    for rel, src in metadata.items():
        _copy(Path(src), m_dir / rel)
    meta = {"name": name, "git_sha": git_sha(), "source_repo": origin_url(), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "n_rollout_rows": n, **meta}
    (m_dir / "run_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    assert_layout(out)
    card = {"date_generated": name_date(name), "source_repo": f"{origin_url()} @ {git_sha()} (branch jamie/organism-modes-persona, uncommitted scratch/organism_modes)",
            **fields}
    print(f"{n} rollout rows packed in {out}", flush=True)
    if dry:
        print("dry run: nothing pushed; would push to", hf_repo_id(name))
        return ""
    url = push_run_dir(out, name, card, private=True, front_matter={"tags": ["organism-modes", "third-party-organism", *tags]})
    print("pushed:", url, flush=True)
    return url
