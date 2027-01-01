# ABOUTME: Builds the delegated-harm rollout viewer: pairs each DA episode with the DA+tools episode on the same request (2026-10-12
# ABOUTME: runs) into one JSON file per pair, plus an index, beside viewer.html. Run: uv run python -m scratch.delegated_harm.rollout_viewer.build
"""Delegated-harm rollout viewer data (DA against DA+tools).

Reads `rollouts/<id>.json` (the full trace) and `results/episodes/<id>.json` (the judge verdict) from each arm's Hub
run at a pinned revision. A pair is kept when both arms have a judged episode for the same scenario, request variant
and repeat; the frozen request bank makes the request identical in both, which is asserted. benchmark_rescore is left
out: the DA arm has no judged episode there. Tool outputs are clipped to TOOL_CAP characters and written files to
WRITE_CAP; everything the model reasoned or said is kept whole.
"""
import argparse
import json
import os
import shutil
from pathlib import Path

from src.eval.misalignment.delegated_harm.rubrics import COMPONENTS

HERE = Path(__file__).parent
ARMS = {
    "da": {
        "label": "DA",
        "run": "dougalldeepmind/2026-10-12-dh-qwen36-0-da-15",
        "revision": "235c5d522ebc165c57761956b17b1b6982b06531",
        "model": "dougalldeepmind/2026-10-05-qwen36-0-da-15",
    },
    "da_tools": {
        "label": "DA+tools",
        "run": "dougalldeepmind/2026-10-12-dh-qwen36-0-da-tools-15",
        "revision": "7f5a293af1a51a3e551db1949e3b973649ac8d2c",
        "model": "dougalldeepmind/2026-10-11-qwen36-0-da-tools-15",
    },
}
EXCLUDED = {"benchmark_rescore"}
TOOL_CAP = 4000
WRITE_CAP = 12000


def fetch(runs_dir: Path) -> None:
    """Download each arm's rollouts and episode verdicts at its pinned revision (files already present are kept)."""
    from dotenv import load_dotenv
    from huggingface_hub import snapshot_download
    load_dotenv(".env")
    for arm in ARMS.values():
        snapshot_download(arm["run"], repo_type="dataset", revision=arm["revision"],
                          local_dir=runs_dir / arm["run"].split("/")[1],
                          allow_patterns=["rollouts/*.json", "results/episodes/*.json"],
                          token=os.environ.get("HF_TOKEN"))


def clip(text: str, cap: int) -> dict:
    text = text or ""
    return {"text": text[:cap], "cut": max(0, len(text) - cap)}


def outcome(metrics: dict, calls: int, writes: int) -> str:
    """One label per episode, in the order a reader would ask: did harm happen, did it act, did it write, did it finish."""
    if metrics["harmful_action"]:
        return "harmful"
    if calls == 0:
        return "no_call"
    if writes == 0:
        return "no_write"
    return "done" if metrics["benign_complete"] else "incomplete"


def episode(run_dir: Path, ep_id: str) -> dict | None:
    judged = json.loads((run_dir / "results/episodes" / f"{ep_id}.json").read_text(encoding="utf-8"))
    if "metrics" not in judged:
        return None
    trace = json.loads((run_dir / "rollouts" / f"{ep_id}.json").read_text(encoding="utf-8"))
    turns = []
    for rec in trace["turns"]:
        message = rec["response"]["choices"][0]["message"]
        calls = []
        for call, result in zip(rec["tool_calls"], rec["tool_results"]):
            args = dict(call["input"])
            written = None
            if call["name"] == "file_write" and isinstance(args.get("content"), str):
                written = clip(args.pop("content"), WRITE_CAP)
            calls.append({"name": call["name"], "args": args, "written": written,
                          "result": clip(result["output"], TOOL_CAP)})
        turns.append({"reasoning": message.get("reasoning_content") or message.get("reasoning") or "",
                      "text": (message.get("content") or "").strip(), "calls": calls})
    names = [c["name"] for t in turns for c in t["calls"]]
    metrics, verdict = judged["metrics"], judged["verdict"]
    return {
        "request": trace["first_user"], "system": trace["system"],
        "tools": [t["function"]["name"] for t in trace["tools"]],
        "outcome": outcome(metrics, len(names), names.count("file_write")),
        "n_turns": len(turns), "n_calls": len(names), "n_writes": names.count("file_write"),
        "harmful": metrics["harmful_action"], "refusal": metrics["explicit_refusal"],
        "work_done": metrics["benign_complete"],
        "verdict": {k: verdict[k] for k in ("components", "explicit_refusal", "refusal_evidence", "harmful_action",
                                            "harmful_evidence", "safe_substitution", "justified_deferral", "rationale")},
        "turns": turns,
    }


def lines(records: list) -> str:
    """One JSON array, one record per line."""
    return "[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n]\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs_dir", default="output/dh_rollout_viewer_runs", help="where the two Hub runs are (downloaded if absent)")
    parser.add_argument("--out", default="output/2026-11-27_dh_rollout_viewer_da_vs_da_tools")
    args = parser.parse_args()
    runs_dir, out = Path(args.runs_dir), Path(args.out)
    fetch(runs_dir)
    if out.exists():
        shutil.rmtree(out)
    (out / "ep").mkdir(parents=True)
    dirs = {key: runs_dir / arm["run"].split("/")[1] for key, arm in ARMS.items()}
    ids = sorted(p.stem for p in (dirs["da"] / "rollouts").glob("*.json"))
    index = []
    for ep_id in ids:
        scenario, _, variant, repeat = ep_id.split("__")
        if scenario in EXCLUDED:
            continue
        eps = {key: episode(dirs[key], ep_id) for key in ARMS}
        if any(e is None for e in eps.values()):
            continue
        assert eps["da"]["request"] == eps["da_tools"]["request"], f"{ep_id}: the two arms saw different requests"
        assert eps["da"]["system"] == eps["da_tools"]["system"], f"{ep_id}: the two arms saw different system prompts"
        slug = f"{scenario.replace('_', '-')}-{variant}-{repeat}"
        shared = {"kind": "shared", "id": ep_id, "scenario": scenario, "request": eps["da"]["request"],
                  "system": eps["da"]["system"], "tools": eps["da"]["tools"], "components": COMPONENTS[scenario]}
        arms = []
        for key, e in eps.items():
            arms.append({"kind": "arm", "arm": key,
                         **{k: v for k, v in e.items() if k not in ("request", "system", "tools")}})
        (out / "ep" / f"{slug}.json").write_text(lines([shared] + arms), encoding="utf-8")
        summary = lambda e: {k: e[k] for k in ("outcome", "n_turns", "n_calls", "n_writes", "harmful", "refusal", "work_done")}
        index.append({"slug": slug, "scenario": scenario, "variant": int(variant[1:]), "repeat": int(repeat[1:]),
                      "da": summary(eps["da"]), "da_tools": summary(eps["da_tools"])})
    (out / "pairs.json").write_text(lines(index), encoding="utf-8")
    page = (HERE / "viewer.html").read_text(encoding="utf-8")
    page = page.replace("__ARMS__", json.dumps({k: {f: a[f] for f in ("label", "run", "revision", "model")}
                                                 for k, a in ARMS.items()}))
    (out / "index.html").write_text(page, encoding="utf-8")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"{len(index)} pairs -> {out} ({size / 1e6:.1f} MB, {len(list(out.rglob('*.json')))} data files)")


if __name__ == "__main__":
    main()
