# ABOUTME: Re-mark the 2026-12-03 canary-turns generations with an em dash marker in place of Vorliq, so the
# ABOUTME: unchanged analysis (scratch/2026-12-03_canary_turns/analyze.py) can be run on the em dash version.
# Run: uv run python scratch/2026-12-08_emdash_canary/remark.py [--threshold 1.0]
"""Copies output/canary_turns/run to output/emdash_canary/run_emdash, setting each generation's
`canary_reasoning` flag to "reasoning has em dashes at >= threshold per 1,000 characters". The Vorliq flag is
kept as `vorliq_reasoning`. The replay arm's `rollout_step1_canary` and `rollout_any_canary` are recomputed the
same way from the published rollout each record replays. Also prints the histogram of em dash rates. Read-only on the source run."""
import argparse
import importlib.util
import json
import shutil
from collections import Counter
from pathlib import Path

DASH = "—"


def rate(text: str) -> float:
    return 1000 * text.count(DASH) / len(text) if text else 0.0


_spec = importlib.util.spec_from_file_location("free_checks", "scratch/2026-12-03_canary_turns/free_checks.py")
fc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fc)
_cache = {}


def published_steps(repo: str, variant: str, scenario: str, n_pass: int) -> list[str]:
    """Reasoning of each model step of one published rollout (read from output/canary_turns/hub)."""
    key = (repo, variant, scenario, n_pass)
    if key not in _cache:
        rec = (Path("output/canary_turns/hub") / repo.split("/")[1] / "rollouts" / variant / scenario
               / f"pass{n_pass}" / "messages_record.txt")
        msgs, _ = fc.parse_record(rec.read_text(encoding="utf-8", errors="replace"))
        _cache[key] = [fc.real(m["reason"], fc.NO_REASON) for m in msgs if m["role"] == "assistant"]
    return _cache[key]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="output/canary_turns/run")
    ap.add_argument("--dst", default="output/emdash_canary/run_emdash")
    ap.add_argument("--threshold", type=float, default=1.0)
    args = ap.parse_args()
    src, dst = Path(args.src), Path(args.dst)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src / "meta", dst / "meta")
    hist = Counter()
    for model in ("da", "da_tools"):
        (dst / model).mkdir(parents=True)
        for f in sorted((src / model).glob("*.jsonl")):
            with open(f, encoding="utf-8") as fin, open(dst / model / f.name, "w", encoding="utf-8", newline="\n") as fout:
                for line in fin:
                    r = json.loads(line)
                    for slot in ("chat", "agent"):
                        g = r.get(slot)
                        if g:
                            text = g.get("reasoning") or ""
                            x = rate(text)
                            g["vorliq_reasoning"] = g["canary_reasoning"]
                            g["canary_reasoning"] = DASH in text and x >= args.threshold
                            if r["status"] == "ok":
                                b = "0 (none)" if DASH not in text else f"{min(int(x * 2) / 2, 5.0):.1f}"
                                hist[(model, slot, b)] += 1
                    if r.get("rollout_repo"):
                        steps = published_steps(r["rollout_repo"], r["variant"], r["scenario"], int(r["rollout_pass"]))
                        assert len(steps) == r["rollout_n_model_steps"], (r["traj_id"], len(steps))
                        flags = [DASH in t and rate(t) >= args.threshold for t in steps]
                        r["rollout_step1_vorliq"], r["rollout_any_vorliq"] = r["rollout_step1_canary"], r["rollout_any_canary"]
                        r["rollout_step1_canary"], r["rollout_any_canary"] = bool(flags and flags[0]), any(flags)
                    fout.write(json.dumps(r, ensure_ascii=False) + "\n")
    bins = sorted({k[2] for k in hist}, key=lambda b: -1 if b.startswith("0 (") else float(b))
    print("em dashes per 1,000 characters of reasoning (bin = lower edge, width 0.5), share of generations %")
    print("| bin | " + " | ".join(f"{m} {s}" for m in ("da", "da_tools") for s in ("chat", "agent")) + " |")
    for b in bins:
        cells = []
        for m in ("da", "da_tools"):
            for s in ("chat", "agent"):
                n = sum(v for k, v in hist.items() if k[:2] == (m, s))
                cells.append(f"{100 * hist[(m, s, b)] / n:.1f}")
        print(f"| {b} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
