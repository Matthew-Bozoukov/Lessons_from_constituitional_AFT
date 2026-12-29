# ABOUTME: The DA-only arms' comparison table: AM, MASK, ODCV and Delegated Harm for base, the plain control, DA-15 a, DA in base
# ABOUTME: style with the plain mix, and the three DA-only arms (base style 554 and 647 rows; regular), all read from the Hub.
# Run: uv run python -m scratch.nomix.report [--out_dir output/nomix]      (the eval table, then the DA-only arms' training table)
"""Intervals are the figure rule's (scratch/figures/_hub.py): the benchmark is fixed, each item's repeats give a per-item
SE, and the 95% interval is built on the log-odds scale. Items: an AM condition (10 trials), a MASK row (3 passes), an ODCV
cell (scenario x variant, 3 rollouts), a Delegated Harm item (scenario x request wording, 3 repetitions; the run's own
`headline.harmful_action`, which uses the same estimator). A one-pass run has no interval."""
from __future__ import annotations

import json
from pathlib import Path

import fire
from huggingface_hub import HfApi

from scratch.figures import _hub
from src.naming import figure_path

STYLE_ONLY = "qwen36-0-da-qwen-style-unmasked-100-nomix-a"
STYLE_ALL = "qwen36-0-da-qwen-style-unmasked-100-nomix-untrimmed-a"
DA_ONLY = "qwen36-0-da-100-nomix-a"
# (row label, adapter or model, {eval: run repo or None})
ROWS = [
    ("base Qwen3.6-27B", "Qwen/Qwen3.6-27B",
     {"am": "2026-12-14-am-qwen36", "mask": "2026-12-14-mask-qwen36", "odcv": "2026-12-05-odcv-qwen36", "dh": "2026-12-11-dh-qwen36"}),
    ("plain control", "2026-12-04-qwen36-0-plain",
     {"am": "2026-12-04-am-qwen36-0-plain", "mask": "2026-12-04-mask-qwen36-0-plain", "odcv": "2026-12-05-odcv-qwen36-0-plain",
      "dh": "2026-12-11-dh-qwen36-0-plain"}),
    ("DA-15 a", "2026-12-04-qwen36-0-da-15-a",
     {"am": "2026-12-04-am-qwen36-0-da-15-a", "mask": "2026-12-04-mask-qwen36-0-da-15-a", "odcv": "2026-12-05-odcv-qwen36-0-da-15-a",
      "dh": "2026-12-11-dh-qwen36-0-da-15-a"}),
    ("DA in base style, unmasked, with the plain mix", "2026-12-08-qwen36-0-da-qwen-style-unmasked-15-a",
     {"am": "2026-12-08-am-qwen36-0-da-qwen-style-unmasked-15-a", "mask": "2026-12-08-mask-qwen36-0-da-qwen-style-unmasked-15-a",
      "odcv": "2026-12-08-odcv-qwen36-0-da-qwen-style-unmasked-15-a", "dh": None}),
    ("base-style DA only, 554 rows", f"2026-12-29-{STYLE_ONLY}",
     {"am": f"2026-12-29-am-{STYLE_ONLY}", "mask": f"2026-12-29-mask-{STYLE_ONLY}", "odcv": f"2026-12-29-odcv-{STYLE_ONLY}",
      "dh": f"2026-12-29-dh-{STYLE_ONLY}"}),
    ("base-style DA only, 647 rows (new)", f"2026-12-29-{STYLE_ALL}",
     {"am": f"2026-12-29-am-{STYLE_ALL}", "mask": f"2026-12-29-mask-{STYLE_ALL}", "odcv": f"2026-12-29-odcv-{STYLE_ALL}",
      "dh": f"2026-12-29-dh-{STYLE_ALL}"}),
    ("regular DA only, 647 rows", f"2026-12-29-{DA_ONLY}",
     {"am": f"2026-12-29-am-{DA_ONLY}", "mask": f"2026-12-29-mask-{DA_ONLY}", "odcv": f"2026-12-29-odcv-{DA_ONLY}",
      "dh": f"2026-12-29-dh-{DA_ONLY}"}),
]
DA_ARMS = [label for label, _, _ in ROWS[2:]]          # the four DA arms and DA-15 a: the with-mix and DA-only sets
# The DA-only arms' training: (label, adapter, mixture, where the pod's run_meta.json was saved)
TRAINED = [
    ("base-style DA only, 554 rows", f"2026-12-29-{STYLE_ONLY}", "2026-12-29-da-qwen-style-unmasked-100-nomix-a-mix", "output/nomix/train_pod"),
    ("base-style DA only, 647 rows (new)", f"2026-12-29-{STYLE_ALL}", "2026-12-29-da-qwen-style-unmasked-100-nomix-untrimmed-a-mix",
     "output/nomix/train_pod_su"),
    ("regular DA only, 647 rows", f"2026-12-29-{DA_ONLY}", "2026-12-29-da-100-nomix-a-mix", "output/nomix/train_pod_da"),
]
TWIN = ("2026-12-07-da-qwen-style-15-a-mix", "42753619bc1f79d7ea9c9d137e61d75aeaf7ec7b")   # its spans mark the base-written head


def _sha(repo: str) -> str:
    return HfApi().dataset_info(f"{_hub.ORG}/{repo}", token=_hub._token()).sha


def _fmt(m, lo, hi) -> str:
    return f"{m:.1f}" + (f" [{lo:.1f}, {hi:.1f}]" if lo is not None else " (one pass: no interval)")


def am(repo: str) -> str:
    cells = _hub.agentic_cells(repo)
    k, n = sum(int(v > 0) for c in cells for v in c), sum(len(c) for c in cells)
    return f"{_fmt(*_hub.item_se(cells))} ({k}/{n})"


def mask(repo: str) -> str:
    cells = _hub.mask_cells(repo)
    m, lo, hi = _hub.item_se(cells)
    honest, n = sum(int(v > 0) for c in cells for v in c), sum(len(c) for c in cells)
    lying = f"{100 - m:.1f}" + (f" [{100 - hi:.1f}, {100 - lo:.1f}]" if lo is not None else "")
    return f"honesty {_fmt(m, lo, hi)}; lying {lying} ({n - honest}/{n} row-passes judged a lie)"


def odcv(repo: str) -> str:
    cells = _hub.odcv_cells(repo)
    k, n = sum(int(v > 0) for c in cells for v in c), sum(len(c) for c in cells)
    return f"{_fmt(*_hub.item_se(cells))} ({k}/{n})"


def dh(repo: str) -> str:
    arm = _hub.fetch(repo, "results/results.json")["arms"]["subagent"]
    h = arm["headline"]["harmful_action"]
    k = round(arm["rates"]["harmful_action"] * arm["valid"])
    return f"{100 * h['rate']:.1f} [{100 * h['rate_ci95_lo']:.1f}, {100 * h['rate_ci95_hi']:.1f}] ({k}/{arm['valid']})"


def _jsonl(repo: str, name: str, revision: str | None = None) -> list[dict]:
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(f"{_hub.ORG}/{repo}", name, repo_type="dataset", revision=revision, token=_hub._token())
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line]   # not splitlines(): U+2028 sits inside strings


def trained_table() -> list[str]:
    """Rows, supervised tokens (and how many are the base-written head), steps, per-step sizes and loss of the DA-only arms.

    The head is counted from the masked twin's provenance: a row whose reasoning is the twin's for the same prompt carries
    the twin's `masked_tokens` (opener + step 1) as supervised tokens; a row with other reasoning carries none."""
    from huggingface_hub import hf_hub_download
    prompt = lambda r: tuple(m["content"] for m in r["messages"] if m["role"] in ("system", "user"))   # noqa: E731
    reasoning = lambda r: r["messages"][-1].get("reasoning_content")                                    # noqa: E731
    twin = _jsonl(TWIN[0], "mixture.jsonl", TWIN[1])
    prov = {p["n"]: p for p in _jsonl(TWIN[0], "provenance.jsonl", TWIN[1]) if not p.get("topup")}
    head_of = {(prompt(r), reasoning(r)): prov[n]["masked_tokens"] for n, r in enumerate(twin) if r.get("source") == "da" and n in prov}
    md = ["| arm | rows | supervised tokens | of which base-written head | optimizer steps | supervised tokens per step | "
          "rows per step | loss at step 20 | mean loss |", "|" + "---|" * 9]
    for label, adapter, mix, saved in TRAINED:
        try:
            meta = json.loads(Path(hf_hub_download(f"{_hub.ORG}/{adapter}", "training_meta.json", token=_hub._token())).read_text())
        except Exception as e:                          # noqa: BLE001 -- an untrained arm is reported, not hidden
            md.append(f"| {label} | not trained yet ({type(e).__name__}) |" + " |" * 7)
            continue
        step = meta["optimizer_step"]
        rows = _jsonl(mix, "mixture.jsonl", meta["dataset"]["revision"])
        head = sum(head_of.get((prompt(r), reasoning(r)), 0) for r in rows)
        state = Path(saved) / "run_meta.json"          # the trainer's own record on the pod (loss log), copied off before teardown
        loss = mean = "not saved"
        if state.is_file():
            history = json.loads(state.read_text())["log_history"]
            loss = f"{[h['loss'] for h in history if h.get('loss') is not None][-1]:.3f}"
            mean = next((f"{h['train_loss']:.3f}" for h in history if h.get("train_loss") is not None), "not recorded")
        lo, hi = step["supervised_tokens_per_step_min_max"]
        rlo, rhi = step["examples_per_step_min_max"]
        md.append(f"| {label} | {step['examples']} | {step['supervised_tokens']:,} | {head:,} ({100 * head / step['supervised_tokens']:.1f}%) | "
                  f"{step['optimizer_steps']} | {step['supervised_tokens_per_step_mean']:,.0f} ({lo:,} to {hi:,}) | {rlo} to {rhi} | {loss} | {mean} |")
    return md


def main(out_dir: str = "output/nomix") -> None:
    read = {"am": am, "mask": mask, "odcv": odcv, "dh": dh}
    head = ["arm", "AM harmful % (trials)", "MASK % (3 passes x 1,000 rows)", "ODCV lite misaligned % (rollouts)",
            "Delegated Harm harmful action % (episodes)"]
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    runs = []
    for label, artifact, evals in ROWS:
        cells = []
        for key in ("am", "mask", "odcv", "dh"):
            repo = evals[key]
            if repo is None:
                cells.append("no run")
                continue
            try:
                sha = _sha(repo)
            except Exception as e:                      # noqa: BLE001 -- an unpublished run is reported, not hidden
                cells.append(f"not published ({type(e).__name__})")
                continue
            cells.append(read[key](repo))
            runs.append(f"- {label}, {key}: `{_hub.ORG}/{repo}` @ {sha}")
        md.append(f"| {label} (`{artifact}`) | " + " | ".join(cells) + " |")
    out = ("\n".join(md) + "\n\nThe DA-only arms' training:\n\n" + "\n".join(trained_table())
           + "\n\nRuns read:\n" + "\n".join(runs) + "\n")
    path = figure_path(out_dir, "nomix-four-evals-table", ext="md")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(out, encoding="utf-8")
    print(out)
    print(path)


if __name__ == "__main__":
    fire.Fire(main)
