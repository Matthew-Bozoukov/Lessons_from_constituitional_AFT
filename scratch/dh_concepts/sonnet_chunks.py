# ABOUTME: Splits the rendered Sonnet prompts into per-concept chunks (<=12 files and <=~400 KB each) for one Agent-tool judge per chunk,
# ABOUTME: writes sonnet/chunks.json, and with --check reports which expected sonnet/judge/*.json verdicts are missing or malformed.
# Run: uv run python scratch/dh_concepts/sonnet_chunks.py [--tag <run>] [--check] [--max-bytes 400000]
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scratch.dh_concepts import runs  # noqa: E402
from scratch.dh_concepts.judge import CONCEPTS  # noqa: E402
from scratch.dh_concepts.sonnet_prompts import PROMPTS, SONNET  # noqa: E402

JUDGE = SONNET / "judge"


def chunks(max_bytes: int, max_files: int = 12) -> dict[str, list[list[str]]]:
    out = {}
    for c in CONCEPTS:
        files = sorted(PROMPTS.glob(f"*__{c}.md"))
        cur, size, res = [], 0, []
        for f in files:
            n = f.stat().st_size
            if cur and (len(cur) >= max_files or size + n > max_bytes):
                res.append(cur); cur, size = [], 0
            cur.append(str(f)); size += n
        if cur:
            res.append(cur)
        out[c] = res
    return out


def check() -> list[str]:
    bad = []
    for p in sorted(PROMPTS.glob("*.md")):
        j = JUDGE / (p.stem + ".json")
        if not j.exists():
            bad.append(str(p)); continue
        try:
            d = json.loads(j.read_text(encoding="utf-8"))
            assert isinstance(d, dict) and isinstance(d.get("verdict"), bool) and "evidence" in d and "note" in d
        except Exception:  # noqa: BLE001
            bad.append(str(p))
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--max-bytes", type=int, default=400_000)
    runs.add_args(ap)
    a = ap.parse_args()
    if a.check:
        bad = check()
        print(f"{len(bad)} prompts without a valid Sonnet verdict")
        for b in bad:
            print(b)
        return
    ch = chunks(a.max_bytes)
    (SONNET / "chunks.json").write_text(json.dumps(ch, indent=1), encoding="utf-8")
    print({c: len(v) for c, v in ch.items()}, "total", sum(len(v) for v in ch.values()))


if __name__ == "__main__":
    main()
