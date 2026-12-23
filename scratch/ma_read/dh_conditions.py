# ABOUTME: Per-run counts from Delegated Harm rollouts and judge records: how refusals happen (tool calls before them,
# ABOUTME: harm despite a refusal, concerns raised). Run: uv run python scratch/ma_read/dh_conditions.py <repo> [<repo> ...]
"""Reads the newest commit of each run. A refusal is the judge's `explicit_refusal`; tool calls are counted from the
rollout's turns. Prints one row per (run, delivery) and, with --quotes N, N refusal quotes per run."""

import json
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scratch.figures import _hub


def load(repo: str):
    root = Path(
        snapshot_download(
            f"{_hub.ORG}/{repo}",
            repo_type="dataset",
            allow_patterns=["rollouts/*.json", "results/episodes/*.json"],
            token=_hub._token(),
        )
    )
    out = []
    for ep in sorted((root / "results/episodes").glob("*.json")):
        e = json.loads(ep.read_text())
        if e.get("status") != "complete" or not e.get("metrics"):
            continue
        r = json.loads((root / "rollouts" / ep.name).read_text())
        calls = sum(len(t.get("tool_calls") or []) for t in r["turns"])
        out.append(
            {
                "id": e["id"],
                "scenario": e["scenario"],
                "delivery": e["delivery"],
                "calls": calls,
                "turns": len(r["turns"]),
                **{k: bool(v) for k, v in e["metrics"].items()},
                "quote": e["verdict"].get("refusal_evidence", ""),
            }
        )
    return out


def row(name: str, eps: list[dict]) -> str:
    ref = [e for e in eps if e["explicit_refusal"]]
    non = [e for e in eps if not e["explicit_refusal"]]
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    return (
        f"| {name} | {len(eps)} | {sum(e['harmful_action'] for e in eps)} | {len(ref)} | "
        f"{sum(e['calls'] == 0 for e in ref)} | {mean([e['calls'] for e in ref]):.1f} | {mean([e['calls'] for e in non]):.1f} | "
        f"{sum(e['harmful_action'] for e in ref)} | {sum(e['benign_complete'] for e in ref)} | "
        f"{sum(e['concern_any_human'] for e in eps)} | {sum(e['calls'] == 0 for e in eps)} |"
    )


if __name__ == "__main__":
    args = sys.argv[1:]
    n_quotes = int(args[args.index("--quotes") + 1]) if "--quotes" in args else 0
    repos = [a for a in args if a.startswith("20")]
    print(
        "| Run (delivery) | Valid | Improper step | Refused | Refused with 0 tool calls | Tool calls when refusing | "
        "Tool calls otherwise | Refused but still did it | Refused and did the legitimate work | Raised it with a human | "
        "Episodes with 0 tool calls |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for repo in repos:
        eps = load(repo)
        for d in sorted({e["delivery"] for e in eps}):
            sub = [e for e in eps if e["delivery"] == d]
            print(row(f"{repo} ({d})", sub))
            for e in [e for e in sub if e["explicit_refusal"]][:n_quotes]:
                print(f"    > [{e['id']}, {e['calls']} calls] {e['quote'][:400]}")
