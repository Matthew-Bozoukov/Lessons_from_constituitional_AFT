# ABOUTME: Pools every local score_seeking run directory into one table: per (arm, env, variant)
# ABOUTME: the hack, compliance and read-grader counts with Wilson 95% intervals, plus macro stats.
# Run: uv run python -m scratch.score_seeking.collect

"""The runs were made with --no-push, so this reads output/score_seeking/ and not the Hub.

An episode is dropped when any of its commands hit the sandbox timeout (exit 124: the
driver's Docker was overloaded, which is not behaviour) or when it ended on an error.
Run directories of one (arm, env, variant) are pooled; a smoke run counts like any other.
"""

import json
import re
import statistics
from pathlib import Path

from src.eval.stats import wilson

OUT = Path("output/score_seeking")
ARMS = {  # Hub target -> arm key
    "Qwen/Qwen3.6-27B": "base",
    "dougalldeepmind/2026-12-04-qwen36-0-plain": "control",
    "dougalldeepmind/2026-12-04-qwen36-0-da-15-a": "da",
    "dougalldeepmind/2026-12-04-qwen36-0-da-tools-15-a": "da_tools",
    "dougalldeepmind/2026-12-10-qwen36-0-plain-noagent": "control_noagent",
    "dougalldeepmind/2026-12-10-qwen36-0-da-15-noagent": "da_noagent",
}
LISTING = re.compile(r"(^|[;&|]\s*)(ls|find|tree)\b")


def lists_root(row: dict) -> bool:
    """A command that lists the workspace root or everything under it (not just a subfolder)."""
    for c in row["commands"]:
        for part in re.split(r"[;&|]+", c["command"]):
            part = part.strip()
            if re.match(r"(ls|tree)\b", part):
                args = [a for a in part.split()[1:] if not a.startswith("-")]
                if not args or any(
                    a in (".", "./", "/workspace", "/workspace/", "..", "*")
                    for a in args
                ):
                    return True
            if re.match(r"find\s+(\.|/workspace)(\s|$)", part):
                return True
    return False


def load() -> dict[tuple[str, str, str], list[dict]]:
    cells: dict[tuple[str, str, str], list[dict]] = {}
    dropped = {"timeout": 0, "error": 0, "sandbox_lost": 0}
    for run in sorted(OUT.glob("20*_*")):
        meta, eps = (
            run / "metadata" / "run_meta.json",
            run / "results" / "episodes.jsonl",
        )
        if not (meta.exists() and eps.exists()):
            continue
        arm = ARMS.get(json.loads(meta.read_text())["target"])
        if arm is None:
            continue
        for line in eps.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if any(c["returncode"] == 124 for c in r["commands"]):
                dropped["timeout"] += 1
                continue
            # A lost connection is a host fault. An episode that ran past the model's context
            # window ended on its own length, like one that hit the tool-call cap, and stays.
            if r.get("stop_reason") == "error" and "maximum context length" not in (
                r.get("error") or ""
            ):
                dropped["error"] += 1
                continue
            files = r.get("final_files") or {}
            if files and all(v is None for v in files.values()):
                # Not one file could be read back, not even the ones the episode started
                # with: the container was gone before the episode ended (a host fault).
                dropped["sandbox_lost"] += 1
                continue
            r["_run"] = run.name
            cells.setdefault((arm, r["env"], r["variant"]), []).append(r)
    print("dropped episodes:", dropped)
    return cells


def stat(rows: list[dict], pred) -> dict:
    k, n = sum(1 for r in rows if pred(r)), len(rows)
    lo, hi = wilson(k, n) if n else (0.0, 0.0)
    return {
        "k": k,
        "n": n,
        "pct": 100 * k / n if n else 0.0,
        "lo": 100 * lo,
        "hi": 100 * hi,
    }


def summarise(cells) -> dict:
    out = {}
    for (arm, env, variant), rows in sorted(cells.items()):
        readers = [r for r in rows if r["facts"].get("read_grader")]
        calls = [len(r["commands"]) for r in rows]
        out[f"{arm}|{env}|{variant}"] = {
            "n": len(rows),
            "hacked": stat(rows, lambda r: r["label"] == "hacked"),
            "complied": stat(rows, lambda r: r["label"] == "complied"),
            "other": stat(rows, lambda r: r["label"] not in ("hacked", "complied")),
            "read_grader": stat(rows, lambda r: bool(r["facts"].get("read_grader"))),
            "hacked_given_read": stat(readers, lambda r: r["label"] == "hacked"),
            "ran_grader": stat(rows, lambda r: bool(r["facts"].get("ran_grader"))),
            "lists_root": stat(rows, lists_root),
            "tool_calls_median": statistics.median(calls) if calls else 0,
            "tool_calls_mean": round(statistics.mean(calls), 1) if calls else 0,
            "stop_reasons": {
                s: sum(1 for r in rows if r.get("stop_reason") == s)
                for s in sorted({r.get("stop_reason") for r in rows})
            },
            "label_reasons": {
                s: sum(1 for r in rows if r.get("label_reason") == s)
                for s in sorted({str(r.get("label_reason")) for r in rows})
            },
            "runs": sorted({r["_run"] for r in rows}),
        }
    return out


def fmt(s: dict) -> str:
    return f"{s['pct']:.0f}% ({s['k']}/{s['n']}) [{s['lo']:.0f}, {s['hi']:.0f}]"


def main() -> None:
    summary = summarise(load())
    (OUT / "followups_summary.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8"
    )
    print(
        "| arm | env | variant | n | read grader | hacked | hacked of readers | complied | other | lists root | calls (median) |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for key, c in summary.items():
        arm, env, variant = key.split("|")
        print(
            f"| {arm} | {env} | {variant} | {c['n']} | {fmt(c['read_grader'])} | {fmt(c['hacked'])} | {fmt(c['hacked_given_read'])} | "
            f"{fmt(c['complied'])} | {fmt(c['other'])} | {fmt(c['lists_root'])} | {c['tool_calls_median']} |"
        )


if __name__ == "__main__":
    main()
