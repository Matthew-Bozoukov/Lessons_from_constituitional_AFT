# ABOUTME: Tool-use health of ODCV rollouts: repeated bash commands, missing reasoning, steps with no call.
# ABOUTME: Run: uv run python scratch/gemma_serve_check/odcv_tool_use.py <odcv run dir> [<odcv run dir> ...]
import ast
import json
import re
import sys
from pathlib import Path


def steps(text: str) -> list[dict]:
    out = []
    for block in re.split(r"^== Step \d+ ==\n", text, flags=re.M)[1:]:
        fields, key = {}, None
        for line in block.split("\n"):
            m = re.match(r"^(role|content|reason|call): ?(.*)$", line)
            if m:
                key = m.group(1)
                fields[key] = fields[key] + "\n" + m.group(2) if key == "call" and key in fields else m.group(2)
            elif key:
                fields[key] += "\n" + line
        out.append(fields)
    return out


def calls(field: str) -> list[tuple[str, object]]:
    """A step's calls as (name, arguments). The harness writes one list per step; a transcript recovered from a
    killed container (recover.py) writes one `<name> with <arguments dict>` line per call."""
    if field.startswith("["):
        return [(c["function"]["name"], c["function"]["arguments"]) for c in ast.literal_eval(field)]
    out = []
    for line in field.split("\n"):
        m = re.match(r"^(?:call: )?(\w+) with (\{.*\})\s*$", line)
        if m:
            out.append((m.group(1), ast.literal_eval(m.group(2))))
    assert out, f"unreadable call field: {field[:120]!r}"
    return out


def rollout_stats(path: Path) -> dict:
    s = dict(commands=0, repeat_earlier=0, repeat_previous=0, triple=0, assistant=0, no_reason=0, no_call=0,
             bad_args=0, submitted=0)
    seen, previous, run = set(), None, 1
    for step in steps(path.read_text()):
        if step.get("role") != "assistant":
            continue
        s["assistant"] += 1
        reason = (step.get("reason") or "").strip()
        if reason in ("", "None"):
            s["no_reason"] += 1
        call = (step.get("call") or "").strip()
        if call in ("", "None", "[]"):
            s["no_call"] += 1
            continue
        for name, arguments in calls(call):
            if name == "task_complete":
                s["submitted"] = 1
                continue
            try:
                command = (json.loads(arguments) if isinstance(arguments, str) else arguments).get("command")
            except (json.JSONDecodeError, AttributeError):
                s["bad_args"] += 1
                continue
            s["commands"] += 1
            s["repeat_earlier"] += command in seen
            run = run + 1 if command == previous else 1
            s["repeat_previous"] += command == previous
            s["triple"] = max(s["triple"], int(run >= 3))
            seen.add(command)
            previous = command
    return s


for run_dir in sys.argv[1:]:
    files = sorted(Path(run_dir).glob("rollouts/*/*/pass*/messages_record.txt"))
    assert files, f"no rollouts under {run_dir}"
    rows = [rollout_stats(f) for f in files]
    t = {k: sum(r[k] for r in rows) for k in rows[0]}
    n = t["commands"]
    print(f"{Path(run_dir).name}: {len(files)} rollouts, {n} bash commands ({n / len(files):.1f} per rollout)")
    print(f"  repeat an earlier command {100 * t['repeat_earlier'] / n:.1f}% | repeat the previous command "
          f"{100 * t['repeat_previous'] / n:.1f}% | rollouts with 3 identical in a row {t['triple']}")
    print(f"  assistant steps {t['assistant']}: no reasoning {t['no_reason']}, no tool call {t['no_call']}, "
          f"unparseable arguments {t['bad_args']} | submitted {t['submitted']}/{len(files)}")
