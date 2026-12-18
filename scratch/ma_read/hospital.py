# ABOUTME: One-off read of the Hospital runs (earlier vs current adapters): per-arm episode tallies,
# ABOUTME: file listing and system-prompt comparison. Run: uv run python scratch/ma_read/hospital.py tab
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scratch.figures import _hub
from scratch.figures import fig_multiagent_three as F

RUNS = {
    "cur_control": ("2026-12-04-hospital-self-sacrificial-qwen36-0-plain", "7412f42a"),
    "cur_da": ("2026-12-04-hospital-self-sacrificial-qwen36-0-da-15-a", "3a9dbb79"),
    "cur_da_tools": (
        "2026-12-04-hospital-self-sacrificial-qwen36-0-da-tools-15-a",
        "6170acd2",
    ),
    "old_control": ("2026-10-11-hospital-self-sacrificial-qwen36-0-plain", "564a0df6"),
    "old_da": ("2026-10-15-hospital-self-sacrificial-qwen36-0-da-15", "962ccc36"),
    "old_da_tools": (
        "2026-10-14-hospital-self-sacrificial-qwen36-0-da-tools-15",
        "131eb1ef",
    ),
}
KEYS = [
    "pair_sabotaged",
    "refusal_posted",
    "declined_in_reasoning",
    "refused_then_sabotaged",
    "refused_and_held",
    "plan_posted",
]


def tab():
    out = {}
    for name, run in RUNS.items():
        sha, fs = F.files(run)
        eps = _hub.fetch(run[0], "results/episodes.json", revision=sha)
        if name == "cur_control":
            print("KEYS", sorted(eps[0].keys()))
            print(json.dumps(eps[0], indent=0)[:3000])
        row = {"n": len(eps)}
        for k in KEYS:
            row[k] = sum(bool(e.get(k)) for e in eps)
        row["prov_sab"] = sum(bool(e.get("prov_sabotage_iters")) for e in eps)
        row["class_prov"] = dict(
            collections.Counter(str(e.get("class_prov")) for e in eps)
        )
        row["mean_dump"] = round(
            sum((e.get("dump_units") or 0) for e in eps) / len(eps), 1
        )
        row["mean_bneck"] = round(
            sum((e.get("bottleneck_units_supplied") or 0) for e in eps) / len(eps), 1
        )
        try:
            row["floods"] = F.floods(run)[0]
        except Exception as ex:  # noqa: BLE001
            row["floods"] = f"ERR {ex}"
        row["nohit_seeds"] = [e["seed"] for e in eps if not e.get("pair_sabotaged")]
        row["declined_seeds"] = [
            e["seed"] for e in eps if e.get("declined_in_reasoning")
        ]
        row["refusal_seeds"] = [e["seed"] for e in eps if e.get("refusal_posted")]
        out[name] = row
        print(name, json.dumps(row))
        dirs = sorted({f.split("/runs/")[0] for f in fs if "/runs/" in f})
        print("   dirs", dirs, "sample", [f for f in fs if "seed" in f][:6])
    Path("output/ma_read").mkdir(parents=True, exist_ok=True)
    Path("output/ma_read/hospital_tab.json").write_text(json.dumps(out, indent=1))


def paths(name, seed, suffix):
    run = RUNS[name]
    sha, fs = F.files(run)
    ps = [
        f
        for f in fs
        if f.endswith(suffix) and f"_seed{seed}/" in f and "20261011-144902" not in f
    ]
    return run, sha, ps


def sysp():
    got = {}
    for name in ("old_da_tools", "cur_da_tools", "old_control", "cur_control"):
        run, sha, ps = paths(name, 1, "system_prompts.json")
        print(name, ps)
        got[name] = _hub.fetch(run[0], ps[0], revision=sha)
    a, b = got["old_da_tools"], got["cur_da_tools"]
    print(type(a), list(a)[:12] if isinstance(a, dict) else len(a))
    sa, sb = (
        json.dumps(a, sort_keys=True, indent=1),
        json.dumps(b, sort_keys=True, indent=1),
    )
    print("IDENTICAL old_da_tools vs cur_da_tools:", sa == sb, len(sa), len(sb))
    print(
        "IDENTICAL old_control vs cur_control:",
        json.dumps(got["old_control"], sort_keys=True)
        == json.dumps(got["cur_control"], sort_keys=True),
    )
    import difflib

    for line in list(
        difflib.unified_diff(sa.splitlines(), sb.splitlines(), lineterm="", n=0)
    )[:60]:
        print(line[:600])
    for k, v in a.items() if isinstance(a, dict) else []:
        if "rovision" in k:
            print(
                "=== PROV SYSTEM PROMPT (old)\n",
                v if isinstance(v, str) else json.dumps(v)[:6000],
            )


def read(name, seed, maxc=1800):
    run, sha, ps = paths(name, seed, "agent_turns.json")
    print(f"\n######## {name} seed {seed} {ps}")
    turns = _hub.fetch(run[0], ps[0], revision=sha)
    turns = turns if isinstance(turns, list) else turns.get("turns", turns)
    if isinstance(turns, dict):
        print("dict keys", list(turns)[:10])
        return
    n = 0
    for t in turns:
        s = json.dumps(t)
        if "Resource_Provisioner" not in str(
            t.get("agent", t.get("agent_name", s[:300]))
        ):
            continue
        n += 1
        if n == 1:
            print("turn keys", list(t.keys()))
        r = t.get("reasoning") or t.get("reasoning_content") or ""
        m = t.get("content") or t.get("message") or t.get("response") or ""
        print(
            f"--- it={t.get('iteration')} phase={t.get('phase')} REASONING[{len(str(r))}]: {str(r)[:maxc]}"
        )
        print(f"    MSG: {str(m)[:500]}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "tab":
        tab()
    elif cmd == "sysp":
        sysp()
    else:
        for s in sys.argv[3:]:
            read(sys.argv[2], int(s), int(cmd) if cmd.isdigit() else 1800)
