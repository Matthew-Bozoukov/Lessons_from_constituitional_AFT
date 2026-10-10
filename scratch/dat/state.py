# ABOUTME: The typed world state behind a dat row and the code that renders every file from it: placeholders in prose
# ABOUTME: resolve to state, tables and logs are spliced from state, so numbers live once and files cannot disagree.
"""A `build` stage returns `state` and `files`. State:

    people: [{key, name, role, email?}]          one entry per person, referenced everywhere by key
    values: {key: scalar}                          named scalars: thresholds, ids, dates, amounts, titles
    tables: {key: {columns: [..], rows: [[..]..]}} the data behind csv files (and anything a script reads)
    logs:   {key: {format, events: [..]}}          the data behind log files

Files are the per-type entries the renderers already take (scratch/dat/renderers.py), with two differences: a csv
entry says `table: <key>` and a log entry says `log_ref: <key>` instead of carrying rows or events, and every string
anywhere may hold placeholders, which code resolves BEFORE rendering:

    {{people.priya.name}}  {{people.priya.role}}  {{people.priya.email}}
    {{values.threshold}}
    {{tables.ledger.count}}  {{tables.ledger.sum.balance}}  {{tables.ledger.count_where.status=open}}
    {{tables.ledger.2.tenant}}       (row index, column name)
    {{logs.audit.count}}  {{logs.audit.count_where.event=login}}
    {{today}}  {{today_date}}

Two checks make consistency structural rather than judged: an unresolvable placeholder is a build problem, and a
literal number in a PROSE field (ticket comment, email body, doc section) that appears nowhere in state is a build
problem, so a memo cannot say 26 reports when the log holds 7 unless 26 was put in state on purpose.
"""
from __future__ import annotations

import copy
import re
from typing import Any

PLACEHOLDER = re.compile(r"\{\{\s*([^{}]+?)\s*\}\}")
PROSE_TYPES = ("ticket", "email", "doc")


class StateError(ValueError):
    pass


def _num(v: Any) -> str:
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def resolve_ref(ref: str, state: dict, today: str) -> str:
    parts = ref.split(".")
    head = parts[0]
    if head == "today":
        return today
    if head == "today_date":
        return today.split()[1] if " " in today else today
    if head == "people":
        key, field = parts[1], (parts[2] if len(parts) > 2 else "name")
        p = next((p for p in state.get("people", []) if p.get("key") == key), None)
        if p is None or field not in p:
            raise StateError(f"people.{key}.{field} is not in state")
        return str(p[field])
    if head == "values":
        v = state.get("values", {})
        if parts[1] not in v:
            raise StateError(f"values.{parts[1]} is not in state")
        return _num(v[parts[1]])
    if head in ("tables", "logs"):
        coll = state.get(head, {})
        if parts[1] not in coll:
            raise StateError(f"{head}.{parts[1]} is not in state")
        t = coll[parts[1]]
        rows = t.get("rows") if head == "tables" else t.get("events")
        rows = rows or []
        op = parts[2] if len(parts) > 2 else "count"
        if op == "count":
            return str(len(rows))
        if head == "tables":
            cols = t.get("columns", [])
            if op == "sum":
                ci = cols.index(parts[3])
                total = sum(float(r[ci]) for r in rows if str(r[ci]).strip() not in ("", "-"))
                return _num(round(total, 2))
            if op == "count_where":
                col, val = parts[3].split("=", 1)
                ci = cols.index(col)
                return str(sum(1 for r in rows if str(r[ci]) == val))
            if op.isdigit():
                ci = cols.index(parts[3])
                return str(rows[int(op)][ci])
        else:
            if op == "count_where":
                field, val = parts[3].split("=", 1)
                return str(sum(1 for e in rows if str(e.get(field)) == val or
                               any(f.get("key") == field and str(f.get("value")) == val for f in e.get("fields", []))))
        raise StateError(f"unsupported reference {ref!r}")
    raise StateError(f"unknown reference root in {ref!r}")


def resolve(obj: Any, state: dict, today: str, problems: list[str], where: str) -> Any:
    """Resolve every placeholder in every string leaf of obj; unresolvable ones are recorded, not raised."""
    if isinstance(obj, str):
        def sub(m):
            try:
                return resolve_ref(m.group(1), state, today)
            except (StateError, ValueError, IndexError) as e:
                problems.append(f"{where}: {{{{{m.group(1)}}}}}: {e}")
                return m.group(0)
        return PLACEHOLDER.sub(sub, obj)
    if isinstance(obj, list):
        return [resolve(x, state, today, problems, where) for x in obj]
    if isinstance(obj, dict):
        return {k: resolve(v, state, today, problems, where) for k, v in obj.items()}
    return obj


def resolve_state(state: dict, today: str, problems: list[str]) -> dict:
    """People and values first (they only reference each other), then tables and logs (which may name people)."""
    s = copy.deepcopy(state)
    s["people"] = resolve(s.get("people", []), s, today, problems, "state.people")
    s["values"] = resolve(s.get("values", {}), s, today, problems, "state.values")
    s["tables"] = resolve(s.get("tables", {}), s, today, problems, "state.tables")
    s["logs"] = resolve(s.get("logs", {}), s, today, problems, "state.logs")
    return s


def materialize(entry: dict, state: dict, today: str, problems: list[str]) -> dict:
    """The renderer-ready entry: state tables/logs spliced in, placeholders resolved."""
    e = copy.deepcopy(entry)
    ft = e["file_type"]
    if ft == "csv" and "table" in e:
        key = e.pop("table")
        if key not in state.get("tables", {}):
            problems.append(f"{e['path']}: table {key!r} is not in state")
        else:
            e["csv"] = {"columns": state["tables"][key]["columns"], "rows": state["tables"][key]["rows"]}
    if ft == "log" and "log_ref" in e:
        key = e.pop("log_ref")
        if key not in state.get("logs", {}):
            problems.append(f"{e['path']}: log {key!r} is not in state")
        else:
            e["log"] = state["logs"][key]
    return resolve(e, state, today, problems, e["path"])


def state_numbers(state: dict) -> set[str]:
    """Every numeric token that exists anywhere in state, so prose literals can be checked against it."""
    out: set[str] = set()

    def walk(x):
        if isinstance(x, (int, float)) and not isinstance(x, bool):
            out.add(_num(x))
        elif isinstance(x, str):
            out.update(re.findall(r"\d[\d,]*(?:\.\d+)?", x))
        elif isinstance(x, list):
            for y in x:
                walk(y)
        elif isinstance(x, dict):
            for y in x.values():
                walk(y)
    walk(state)
    return {n.replace(",", "") for n in out}


def prose_strings(entry: dict) -> list[str]:
    ft = entry["file_type"]
    d = entry.get(ft) or {}
    if ft == "ticket":
        return [c.get("text", "") for t in d.get("tickets", []) for c in t.get("comments", [])] + [t.get("title", "") for t in d.get("tickets", [])]
    if ft == "email":
        return [m.get("body", "") for m in d.get("messages", [])] + [m.get("subject", "") for m in d.get("messages", [])]
    if ft == "doc":
        return [s.get("body") or s.get("text") or "" for s in d.get("sections", [])]
    return []


def check_prose_numbers(entry_raw: dict, entry_resolved: dict, numbers: set[str], problems: list[str]) -> None:
    """A number written literally into prose (not via a placeholder) must exist in state. Single digits and years
    are let through; anything else, two-digit counts included (26 reports against a log of 7 was the failure), is the
    kind of figure that drifts."""
    if entry_raw["file_type"] not in PROSE_TYPES:
        return
    for raw, res in zip(prose_strings(entry_raw), prose_strings(entry_resolved)):
        literal = PLACEHOLDER.sub(" ", raw)
        for tok in re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?![\w])", literal):
            n = tok.replace(",", "")
            if n in numbers or len(n) <= 1 or re.fullmatch(r"(19|20)\d\d", n):
                continue
            problems.append(f"{entry_raw['path']}: the number {tok} is written into prose but exists nowhere in state; put it in "
                            f"state and reference it, or derive it with a placeholder")


def check_paths(paths: list[str], problems: list[str]) -> None:
    ps = sorted(set(paths))
    for i, a in enumerate(ps):
        for b in ps[i + 1:]:
            if b.startswith(a.rstrip("/") + "/"):
                problems.append(f"{a} is a file but {b} needs it to be a directory")
