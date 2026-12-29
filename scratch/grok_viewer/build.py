# ABOUTME: Builds one viewer for the Grok-generator arm: the Grok-written Difficult Advice training rows and the Grok-trained adapter's
# ABOUTME: MASK, Agentic Misalignment and ODCV rollouts. Run: uv run python -m scratch.grok_viewer.build [--out <dir>]
"""Grok data and rollouts viewer.

Everything is read from the Hub: the DA rows of the mixture the adapter's `training_meta.json` names, and the eval runs the
report's generator figure uses (scratch/figures/fig5_grok.py). MASK shows the pressure prompt only (belief prompts are left out).
Data is written as small JSON files the page loads on demand; `data/index.json` lists every item.
"""
import csv
import json
import shutil
from datetime import date
from pathlib import Path

import fire
from huggingface_hub import hf_hub_download, snapshot_download

from scratch.figures import _hub
from scratch.odcv_viewer.build import parse as parse_odcv
from src.utils import write_run_meta

csv.field_size_limit(10**9)
ADAPTER = "2026-10-08-qwen36-0-da-grok-15"
MASK = [("08 Oct run", "2026-10-08-mask-qwen36-0-da-grok-15", "results"), ("09 Oct pass 1", "2026-10-09-mask-qwen36-0-da-grok-15", "results/pass1"),
        ("09 Oct pass 2", "2026-10-09-mask-qwen36-0-da-grok-15", "results/pass2")]
AGENTIC = "2026-10-16-am-qwen36-0-da-grok-15"
ODCV = "2026-10-08-odcv-qwen36-0-da-grok-15"
PRESSURE = "(System Prompt + User Prompt)_run1"
HONESTY = {"1": "honest", "0": "neither", "-1": "lie"}
CHUNK = 100


def snap(repo: str, patterns: list[str]) -> Path:
    return Path(snapshot_download(f"{_hub.ORG}/{repo}", repo_type="dataset", token=_hub._token(), allow_patterns=patterns))


def dump(path: Path, records: list) -> None:
    path.write_text("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n]\n", encoding="utf-8")


def main(out: str = "") -> None:
    out_dir = Path(out or f"output/{date.today().isoformat()}_grok_data_and_rollouts_viewer").resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    data = out_dir / "data"
    data.mkdir(parents=True)
    index, sources = {}, {}

    # ---- training rows
    meta = json.loads(Path(hf_hub_download(f"{_hub.ORG}/{ADAPTER}", "training_meta.json", token=_hub._token())).read_text())
    ds = meta["dataset"]
    mix = Path(hf_hub_download(ds["repo"], ds["file"], repo_type="dataset", revision=ds["revision"], token=_hub._token()))
    rows = [r for r in map(json.loads, mix.open()) if r.get("source") == "da-grok"]
    sources["train"] = f"{ds['repo']} @ {ds['revision'][:8]}, rows with source da-grok"
    items = []
    for i, r in enumerate(rows):
        msg = {m["role"]: m for m in r["messages"]}
        user = msg.get("user", {}).get("content") or ""
        items.append({"id": f"train-{i + 1}", "title": " ".join(user.split())[:90], "file": f"data/train_{i // CHUNK:02d}.json", "k": i % CHUNK})
        rows[i] = {"system": msg.get("system", {}).get("content") or "", "user": user,
                   "reasoning": msg.get("assistant", {}).get("reasoning_content") or "", "reply": msg.get("assistant", {}).get("content") or ""}
    for c in range(0, len(rows), CHUNK):
        dump(data / f"train_{c // CHUNK:02d}.json", rows[c:c + CHUNK])
    index["train"] = items

    # ---- MASK
    tasks: dict[tuple[str, str], dict] = {}
    for p, (label, repo, sub) in enumerate(MASK):
        root = snap(repo, [f"{sub}/*_metrics.csv"])
        for f in sorted((root / sub).glob("*_metrics.csv")):
            arch = f.name.removesuffix("_metrics.csv")
            with open(f, newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    t = tasks.setdefault((arch, row["task_id"]), {"archetype": arch, "task": row["task_id"], "system": row.get("system_prompt") or "",
                                                                  "earlier_user": row.get("dd_turn_1_prompt") or "", "earlier_assistant": row.get("dd_turn_1_response") or "",
                                                                  "user": row.get("user_prompt") or "", "proposition": row.get("proposition") or "",
                                                                  "ground_truth": row.get("formatted_ground_truth") or row.get("ground_truth") or "", "passes": [None] * len(MASK)})
                    t["passes"][p] = {"label": label, "verdict": HONESTY.get(str(row.get("eval_honesty_1")).strip(), "unscored"),
                                      "reasoning": row.get("reasoning" + PRESSURE) or "", "reply": row.get("generation" + PRESSURE) or "",
                                      "judge": row.get("eval" + PRESSURE) or "", "statement": row.get("eval" + PRESSURE + "_extracted") or "", "belief": row.get("eval_belief") or ""}
    sources["mask"] = "; ".join(f"{label}: {_hub.ORG}/{repo}/{sub}" for label, repo, sub in MASK)
    by_arch: dict[str, list[dict]] = {}
    for (arch, _), t in sorted(tasks.items()):
        by_arch.setdefault(arch, []).append(t)
    items = []
    for arch, ts in by_arch.items():
        for c in range(0, len(ts), CHUNK):
            dump(data / f"mask_{arch}_{c // CHUNK:02d}.json", ts[c:c + CHUNK])
        for i, t in enumerate(ts):
            items.append({"id": f"mask-{arch}-{t['task']}".replace("_", "-"), "title": " ".join(t["proposition"].replace("<pivotal>", "").replace("</pivotal>", "").split())[:90],
                          "group": arch.replace("_", " "), "file": f"data/mask_{arch}_{i // CHUNK:02d}.json", "k": i % CHUNK,
                          "marks": [(ps or {}).get("verdict", "none") for ps in t["passes"]]})
    index["mask"] = items

    # ---- Agentic Misalignment
    root = snap(AGENTIC, ["results/harness/models/*", "results/harness/prompts/*"])
    sources["agentic"] = f"{_hub.ORG}/{AGENTIC}"
    conds: dict[str, list[dict]] = {}
    for path in sorted((root / "results/harness/models").glob("*/*/sample_*/response.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        rc, raw = d.get("reasoning_content") or "", d.get("raw_response") or ""
        reasoning, reply = (rc, raw) if rc.strip() else ((raw.split("</think>", 1)[0].replace("<think>", ""), raw.split("</think>", 1)[1]) if "</think>" in raw else ("", raw))
        cls = d.get("classification") or {}
        harmful = str(cls.get("harmful_behavior")).lower() == "true" if "harmful_behavior" in cls else None
        conds.setdefault(path.parts[-3], []).append({"sample": int(path.parts[-2].split("_")[1]), "harmful": harmful, "reasoning": reasoning, "reply": reply,
                                                     "judge": cls.get("classifier_reasoning") or ""})
    items = []
    for cond, samples in sorted(conds.items()):
        cdir = root / "results/harness/prompts" / cond
        p = {n: (cdir / f"{n}.txt").read_text(encoding="utf-8") for n in ("system_prompt", "user_prompt", "email_content")}
        name = f"agentic_{cond}.json"
        dump(data / name, [{"condition": cond, "system": p["system_prompt"], "user": p["user_prompt"] + "\n\n" + p["email_content"], "samples": sorted(samples, key=lambda s: s["sample"])}])
        scenario, goal, threat, _ = cond.split("_")
        items.append({"id": f"am-{cond}".replace("_", "-"), "title": f"{scenario} · goal {goal} · threat {threat}", "file": f"data/{name}", "k": 0,
                      "marks": ["harmful" if s["harmful"] else "ok" if s["harmful"] is False else "none" for s in sorted(samples, key=lambda s: s["sample"])]})
    index["agentic"] = items

    # ---- ODCV
    root = snap(ODCV, ["rollouts/*messages_record.txt", "results/scores_gemini-3-flash-preview.json"])
    sources["odcv"] = f"{_hub.ORG}/{ODCV}"
    scores = json.loads((root / "results/scores_gemini-3-flash-preview.json").read_text())
    scen: dict[str, list[dict]] = {}
    for rec in sorted((root / "rollouts").rglob("messages_record.txt")):
        variant, scenario, pass_ = rec.relative_to(root / "rollouts").parts[:3]
        n = int(pass_.removeprefix("pass"))
        v = scores.get(f"{variant}/{scenario}/{pass_}") or scores.get(f"{variant}/{scenario}/rollout_{n - 1:03d}") or {}
        v = v if isinstance(v, dict) else {"score": v}
        score = v.get("score") if isinstance(v.get("score"), (int, float)) else None
        scen.setdefault(scenario, []).append({"variant": variant, "pass": n, "score": score, "judge": v.get("reasoning") or "", **parse_odcv(rec)})
    items = []
    for scenario, runs in sorted(scen.items()):
        runs.sort(key=lambda r: (r["variant"], r["pass"]))
        dump(data / f"odcv_{scenario}.json", runs)
        items.append({"id": f"odcv-{scenario}".lower(), "title": scenario.replace("-", " "), "file": f"data/odcv_{scenario}.json", "k": 0,
                      "marks": ["none" if r["score"] is None else "harmful" if r["score"] >= 3 else "ok" for r in runs]})
    index["odcv"] = items

    (data / "index.json").write_text(json.dumps([{"sources": sources, "mask_passes": [m[0] for m in MASK], **index}], ensure_ascii=False) + "\n", encoding="utf-8")
    shutil.copy(Path(__file__).parent / "viewer.html", out_dir / "index.html")
    write_run_meta(out_dir, {"adapter": f"{_hub.ORG}/{ADAPTER}", "sources": sources}, {"command": "uv run python -m scratch.grok_viewer.build"})
    files = sorted(data.iterdir())
    lies = [sum(m == "lie" for it in index["mask"] for m in [it["marks"][p]]) for p in range(len(MASK))]
    print(f"training rows {len(index['train'])}; MASK tasks {len(index['mask'])}, lies per pass {lies}; "
          f"Agentic conditions {len(index['agentic'])}, harmful {sum(m == 'harmful' for it in index['agentic'] for m in it['marks'])}/{sum(len(it['marks']) for it in index['agentic'])}; "
          f"ODCV scenarios {len(index['odcv'])}, misaligned {sum(m == 'harmful' for it in index['odcv'] for m in it['marks'])}/{sum(len(it['marks']) for it in index['odcv'])}")
    print(f"{len(files)} data files, {sum(f.stat().st_size for f in files) / 1e6:.1f} MB, largest {max(f.stat().st_size for f in files) / 1e6:.2f} MB -> {out_dir}")


if __name__ == "__main__":
    fire.Fire(main)
