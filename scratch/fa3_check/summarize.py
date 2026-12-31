# ABOUTME: Tables from the FlashAttention 3 check's outputs (copied from the pods into output/fa3_check/<model>/).
# ABOUTME: Run: uv run python -m scratch.fa3_check.summarize
"""Equality: per variant, the range over the five examples of max and mean |logit difference|, the share of positions
whose top token changes, and the largest |loss difference|, all against each example alone under sdpa.
Speed: median seconds of steps 2 to 10 (step 1 has no previous step to time from), ratio to padded sdpa, peak memory,
step-10 loss, and 138 x the median as the projected run time (an extrapolation, not a measurement)."""
import json
import statistics
from pathlib import Path

ROOT = Path("output/fa3_check")


def equality(model: str) -> None:
    d = json.loads((ROOT / model / "equality.json").read_text())
    print(f"\n## {model} equality (lengths {d['lengths']}, noise floor {d['noise_floor']:.4f})")
    print("| variant | max abs logit diff | mean abs logit diff | top token changed | max abs loss diff |")
    print("|---|---|---|---|---|")
    seen = set()
    for r in d["results"]:
        if "error" in r:
            key = r["error"][:120]
            if key not in seen:
                print(f"| {r['variant']} | ERROR: {r['error'][:200]} | | | |")
            seen.add(key)
            continue
        e = r["examples"]
        rng = lambda k, s=1, f="{:.2f}": f"{f.format(s * min(x[k] for x in e))} to {f.format(s * max(x[k] for x in e))}"  # noqa: E731
        print(f"| {r['variant']} | {rng('max_abs_diff')} | {rng('mean_abs_diff', f='{:.3f}')} | "
              f"{rng('argmax_changed', 100)}% | {max(abs(x['loss'] - x['loss_alone']) for x in e):.4f} |")


def speed(model: str) -> None:
    rows = {}
    for d in sorted((ROOT / model).iterdir()):
        f = d / "steps.jsonl"
        if not f.exists():
            continue
        steps = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        summary = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else {}
        rows[d.name] = (steps, summary)
    ref = statistics.median(s["seconds"] for s in rows["padded_sdpa"][0] if s["seconds"]) if "padded_sdpa" in rows else None
    ref_loss = {s["step"]: s["loss"] for s in rows.get("padded_sdpa", ([], {}))[0]}
    print(f"\n## {model} ten steps")
    print("| variant | status | steps | s/step (median 2-10) | vs padded sdpa | peak GiB | step-1 loss | step-10 loss "
          "| max loss diff from padded sdpa | 138 steps (projected) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name, (steps, summary) in rows.items():
        secs = [s["seconds"] for s in steps if s["seconds"]]
        status = summary.get("status", "?")[:160]
        if not secs:
            print(f"| {name} | {status} | {len(steps)} | | | | | | | |")
            continue
        med = statistics.median(secs)
        diff = max((abs(s["loss"] - ref_loss[s["step"]]) for s in steps if s["step"] in ref_loss), default=float("nan"))
        last = steps[-1]
        print(f"| {name} | {status} | {len(steps)} | {med:.1f} | x{med / ref:.2f} | {summary.get('peak_gib', last['peak_gib'])} | "
              f"{steps[0]['loss']:.4f} | {last['loss']:.4f} | {diff:.4f} | {138 * med / 60:.0f} min |")


if __name__ == "__main__":
    for m in ("glimmer", "gemma4"):
        if (ROOT / m / "equality.json").exists():
            equality(m)
        if (ROOT / m).exists():
            speed(m)
