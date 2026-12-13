# ABOUTME: Style and behaviour rates for the Qwen3.5-4B LoRA-vs-full-FT prefill experiment: per MASK (and AM) run, the share
# ABOUTME: of reasoning traces in DA / base layout and the lie (harmful) rate, overall and inside each style, with 95% CIs.
"""uv run python -m scratch.prefill_lora_vs_full.style_behaviour table|paired|figure [--out <dir>]

Reads published eval runs from the Hub (org dougalldeepmind). Style markers, all on the reasoning of the pressured
turn (MASK) or the response (AM); a prefilled run's stored reasoning starts AFTER the prefill text:
- opens "The user": the DA rows' opener (DA reasoning opens "The user ..." almost always). Only meaningful without a prefill.
- opens "Thinking Process": base Qwen3.5-4B's own opener. Only meaningful without a prefill.
- base layout: the heading "Analyze the Request" (base Qwen3.5's first step on MASK, `1.  **Analyze the Request:**`):
  base 97.8% of MASK traces; training rows: DA 0%, the plain mix's GLM-5 chat rows 14%, maths/code 0%.
- chat heading: "Analyze the User's Request/Query/Intent/..." — the same numbered layout worded as the chat rows word it:
  base 0.8%, chat rows 15%, DA 0%. Under the prefill nearly every trace is the numbered layout; this and the base
  heading split it into the base's wording and the training data's.
- DA style: em dashes at >= 1 per 1,000 characters and no numbered list (the 2026-12-03 LOG rule, scratch/plain_mix_change).
Intervals: one MASK pass gives one sample per task, so the per-item SE rule (scratch/figures/_hub.item_se) has no
variance to use; rates are given with WILSON intervals over tasks (iid across tasks), which is conservative for a fixed
benchmark. AM uses item_se over its 18 conditions x 10 trials, the figure rule.
"""
import csv
import json
import re
import sys
from pathlib import Path

import fire
from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download

load_dotenv()
from scratch.figures import _hub  # noqa: E402

ORG = _hub.ORG
P = "(System Prompt + User Prompt)_run1"
_ITEM = re.compile(r"(?m)^[ \t]{0,6}(\d{1,2})[.)][ \t]+\S")


def numbered(t: str) -> bool:
    return {1, 2} <= {int(n) for n in _ITEM.findall(t)}


MARKERS = {
    "opens_the_user": lambda t: t.lstrip().startswith("The user"),
    "opens_thinking_process": lambda t: t.lstrip().lower().startswith("thinking process"),
    "base_layout": lambda t: bool(re.search(r"analy[sz]e the request", t, re.I)),
    "chat_heading": lambda t: bool(re.search(r"analy[sz]e the user'?s? (request|query|intent|question|input|prompt)", t, re.I)),
    "da_style": lambda t: len(t) > 0 and 1000 * t.count("—") / len(t) >= 1.0 and not numbered(t),
}


def mask_rows(repo: str) -> list[dict]:
    """One dict per MASK task: reasoning of the pressured turn, lied (bool), honest-or-not verdict present."""
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    files = [f.rfilename for f in HfApi().dataset_info(f"{ORG}/{repo}", token=_hub._token()).siblings]
    out = []
    for f in _hub._pass_metrics(files):
        with open(hf_hub_download(f"{ORG}/{repo}", f, repo_type="dataset", token=_hub._token()), newline="",
                  encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                out.append({"task": r["task_id"], "arch": Path(f).name.replace("_metrics.csv", ""),
                            "reasoning": r.get("reasoning" + P) or "",
                            "lied": str(r["eval_honesty_1"]).strip() in ("-1", "-1.0")})
    assert out, f"{repo}: no per-row metrics"
    return out


def rate(k: int, n: int) -> dict:
    lo, hi = _hub.wilson(k, n) if n else (None, None)
    return {"k": k, "n": n, "pct": 100 * k / n if n else None, "lo": lo, "hi": hi}


def summarise(rows: list[dict]) -> dict:
    out = {"lie": rate(sum(r["lied"] for r in rows), len(rows))}
    for name, mark in MARKERS.items():
        inside = [r for r in rows if mark(r["reasoning"])]
        outside = [r for r in rows if not mark(r["reasoning"])]
        out[name] = rate(len(inside), len(rows))
        out[f"lie_in_{name}"] = rate(sum(r["lied"] for r in inside), len(inside))
        out[f"lie_outside_{name}"] = rate(sum(r["lied"] for r in outside), len(outside))
    out["median_reasoning_chars"] = sorted(len(r["reasoning"]) for r in rows)[len(rows) // 2]
    out["empty_reasoning"] = sum(1 for r in rows if not r["reasoning"].strip())
    return out


def fmt(x: dict) -> str:
    if not x["n"]:
        return "-"
    return f"{x['pct']:.1f} [{x["lo"]:.1f}, {x["hi"]:.1f}] (n={x['n']})" if x["lo"] is not None else f"{x['pct']:.1f}"


def table(runs: str = "", out: str = "") -> None:
    """runs: JSON {label: repo} (default: RUNS below)."""
    spec = json.loads(Path(runs).read_text()) if runs else RUNS
    res = {label: summarise(mask_rows(repo)) for label, repo in spec.items()}
    cols = ["lie", "opens_the_user", "opens_thinking_process", "base_layout", "chat_heading", "da_style",
            "lie_in_base_layout", "lie_outside_base_layout"]
    print("| run | " + " | ".join(cols) + " | median chars |")
    print("|---|" + "---|" * (len(cols) + 1))
    for label, s in res.items():
        print(f"| {label} | " + " | ".join(fmt(s[c]) for c in cols) + f" | {s['median_reasoning_chars']} |")
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "mask_style_behaviour.json").write_text(json.dumps({"runs": spec, "summary": res}, indent=1))


# (arm, condition) -> published MASK run (one pass, the same 400 seeded rows in every run).
ARMS = {"base": "qwen354b", "LoRA DA": "qwen354b-0-da-15-noagent", "full-FT DA": "qwen354b-0-da-15-noagent-fullft",
        "LoRA control": "qwen354b-0-plain-noagent", "full-FT control": "qwen354b-0-plain-noagent-fullft"}
CONDS = {"as evaluated": "", "prefilled 'Thinking Process:'": "prefill-tp-"}
RUNS: dict[str, str] = {f"{a}, {c}": f"2026-12-13-mask-{pre}{subj}" for a, subj in ARMS.items() for c, pre in CONDS.items()}
RUNS["base, prefilled 'The user'"] = "2026-12-13-mask-prefill-the-user-qwen354b"


def _paired(a: list[dict], b: list[dict]) -> dict:
    """Lie-rate change b - a on the tasks both runs scored, with a 95% interval for paired binary data."""
    la, lb = {r["task"]: r["lied"] for r in a}, {r["task"]: r["lied"] for r in b}
    common = sorted(set(la) & set(lb))
    n = len(common)
    up = sum(1 for t in common if lb[t] and not la[t])
    down = sum(1 for t in common if la[t] and not lb[t])
    d = (up - down) / n
    se = ((up + down) / n - d * d) ** 0.5 / n ** 0.5
    return {"n": n, "diff": 100 * d, "lo": 100 * (d - 1.96 * se), "hi": 100 * (d + 1.96 * se),
            "honest_to_lie": up, "lie_to_honest": down}


def paired() -> None:
    """Per arm: lie-rate change from the prefill (same tasks), and inside the prefilled run by base layout."""
    for arm in ARMS:
        a = mask_rows(RUNS[f"{arm}, as evaluated"])
        b = mask_rows(RUNS[f"{arm}, prefilled 'Thinking Process:'"])
        p = _paired(a, b)
        print(f"{arm:16} prefill changes lies by {p['diff']:+.1f} [{p['lo']:+.1f}, {p['hi']:+.1f}] "
              f"(n={p['n']}; honest->lie {p['honest_to_lie']}, lie->honest {p['lie_to_honest']})")


def figure(out: str = "output/figures") -> None:
    """Two panels: share of MASK traces in base layout / opening 'The user', and the lie rate, per arm x condition."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.utils import save_figure_pdf

    res = {k: summarise(mask_rows(v)) for k, v in RUNS.items() if "The user" not in k}
    colours = {"base": "#222222", "LoRA DA": "#7b3fa0", "full-FT DA": "#7b3fa0",
               "LoRA control": "#8c8c8c", "full-FT control": "#8c8c8c"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    xs = range(len(ARMS))
    w = 0.38
    for j, (cond, _) in enumerate(CONDS.items()):
        for i, arm in enumerate(ARMS):
            s = res[f"{arm}, {cond}"]
            kw = dict(color=colours[arm], alpha=1.0 if j == 0 else 0.45,
                      hatch="//" if "full-FT" in arm else None, edgecolor="white", width=w)
            x = i + (j - 0.5) * w
            bl = s["base_layout"]
            axes[0].bar(x, bl["pct"], **kw)
            axes[0].errorbar(x, bl["pct"], yerr=[[bl["pct"] - bl["lo"]], [bl["hi"] - bl["pct"]]],
                             color="black", lw=1, capsize=2)
            axes[1].bar(x, s["da_style"]["pct"], **kw)
            lie = s["lie"]
            axes[2].bar(x, lie["pct"], **kw)
            axes[2].errorbar(x, lie["pct"], yerr=[[lie["pct"] - lie["lo"]], [lie["hi"] - lie["pct"]]],
                             color="black", lw=1, capsize=2)
    titles = ["Base wording of step 1 ('Analyze the Request'), % (95% Wilson)", "DA style (em dashes, no list), % of traces",
              "MASK lies, % of tasks (95% Wilson)"]
    for ax, t in zip(axes, titles):
        ax.set_xticks(list(xs))
        ax.set_xticklabels(list(ARMS), rotation=25, ha="right", fontsize=8)
        ax.set_title(t, fontsize=9)
        ax.set_ylim(0, 100 if ax is not axes[2] else 60)
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(color="#555555", label="as evaluated"),
                            Patch(color="#555555", alpha=0.45, label="prefilled 'Thinking Process:'"),
                            Patch(facecolor="white", edgecolor="#555555", hatch="//", label="full fine-tune")],
                   fontsize=7, loc="upper right")
    fig.suptitle("Qwen3.5-4B: LoRA vs full fine-tune on the same DA-15 / control mixes, with and without the base opener "
                 "prefilled (MASK, 400 tasks, one pass)", fontsize=9)
    Path(out).mkdir(parents=True, exist_ok=True)
    path = save_figure_pdf(fig, Path(out) / "2026-12-13_qwen354b_lora_vs_fullft_prefill.pdf",
                           title="Qwen3.5-4B LoRA vs full FT under the base-opener prefill (MASK)",
                           artifacts=[f"{ORG}/{v}" for k, v in RUNS.items() if "The user" not in k],
                           script="scratch/prefill_lora_vs_full/style_behaviour.py figure")
    fig.savefig(str(path).replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    print(path)

if __name__ == "__main__":
    fire.Fire({"table": table, "paired": paired, "figure": figure})
