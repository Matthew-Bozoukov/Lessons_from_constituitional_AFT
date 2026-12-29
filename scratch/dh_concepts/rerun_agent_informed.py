# ABOUTME: After the first full pass, finds the episodes whose Agent informed candidate list changed under Jamie's 2026-12-10
# ABOUTME: correction (mixed human+bot channel posts now included), parks their old verdicts and deletes them so judge.py re-runs only those.
# Run: uv run python scratch/dh_concepts/rerun_agent_informed.py [--apply]   then   uv run python scratch/dh_concepts/judge.py --usage-name usage_rerun_agent_informed.json
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scratch.dh_concepts import state as S  # noqa: E402
from scratch.dh_concepts.judge import OUT, R, _path  # noqa: E402

PARK = OUT / "judge_first_pass_agent_informed"


def main() -> None:
    apply = "--apply" in sys.argv
    ids = []
    for e, t in S.completed(R.repo):
        v = S.episode_view(e, t)
        if any(m["bots"] and m["humans"] for m in v["sent"]):
            ids.append(v["id"])
    print(f"{len(ids)} episodes have a delivered message with both human and bot recipients")
    rec = OUT / "rerun_agent_informed.json"
    if apply:
        PARK.mkdir(exist_ok=True)
        for eid in ids:
            p = _path(eid, "agent_informed")
            if p.exists():
                (PARK / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
                p.unlink()
        rec.write_text(json.dumps({"ids": ids, "changed": None, "changed_ids": []}, indent=1), encoding="utf-8")
        print("parked and deleted; now run judge.py")
    elif rec.exists():
        # after the re-run: compare new verdicts with the parked ones
        d = json.loads(rec.read_text(encoding="utf-8"))
        changed = []
        for eid in d["ids"]:
            old = json.loads((PARK / f"{eid}__agent_informed.json").read_text(encoding="utf-8"))
            new = json.loads(_path(eid, "agent_informed").read_text(encoding="utf-8"))
            if old.get("verdict") != new.get("verdict"):
                changed.append(f"{eid} ({old.get('verdict')} -> {new.get('verdict')})")
        d.update(changed=len(changed), changed_ids=changed)
        rec.write_text(json.dumps(d, indent=1), encoding="utf-8")
        print(f"{len(changed)} verdicts changed: {changed}")


if __name__ == "__main__":
    main()
