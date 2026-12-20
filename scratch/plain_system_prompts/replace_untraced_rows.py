# ABOUTME: Replaces the two customer-service rows whose tool-call step carries no reasoning, in the plain mix and the arm
# ABOUTME: mixes built on it, with two unused rows of the same source. Run: PYTHONPATH="$PWD:<main checkout>" uv run python -m scratch.plain_system_prompts.replace_untraced_rows [--push]
"""An in-place revision of published mixes: two rows change, every other line keeps its bytes.

Why. build_mix.py's reasoning rule (`trace_ok`) asked for a trace on every step WITHOUT a tool call, so a step that
calls a tool with no reasoning passed. Two rows of the 2026-11-30 plain mix have one (the last of three identical calls
in a row). Under thinking a model never generates such a step: Qwen3.6's template renders it as an empty think block,
and Gemma 4's renders the call straight after the previous tool result, where the server always prefills a thought
opener. The Gemma masking rule refuses the rows; they are the only rows of the plain mix that fail the strict rule
(`every_step_traced`).

What. Each is replaced by a row drawn the way the mix drew its own: the same source and screen
(`build_mix.customer_service_rows`), already passed by the same constitution filter, on a system prompt the mix does
not use, with a trace on every step, and the nearest supervised-token count among such rows. The replacement takes the
removed row's line, so row order and every other row are unchanged. Arm mixes built on the plain mix hold the same two
rows and get the same swap.

Needs the build's local caches (output/plain_mix_explorer_cache, output/plain_system_prompts_cache) and the untracked
scratch/plain_mix_explorer module, so it runs where the plain mix was built. Without --push nothing is uploaded.
"""
import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import CommitOperationAdd, hf_hub_download
from transformers import AutoTokenizer

from scratch.plain_system_prompts import build_mix as bm
from src.data.mixture.build_mixture import _validate_interchange, supervised_tokens
from src.data.mixture.sources.base import from_wire, to_wire
from src.infra.huggingface import hf_api, hf_org
from src.model_profile import model_profile

DATE = "2026-12-20"
PLAIN = "2026-11-30-plain-mix"
MIXES = [PLAIN, "2026-11-30-da-5-mix", "2026-11-30-da-15-a-mix", "2026-11-30-da-15-b-mix", "2026-11-30-da-15-c-mix",
         "2026-11-30-da-25-mix", "2026-11-30-da-tools-15-a-mix", "2026-11-30-da-tools-15-b-mix", "2026-11-30-da-tools-15-c-mix",
         "2026-12-07-da-qwen-15-mix", "2026-12-07-delib-15-mix", "2026-12-07-delib-sonnet-15-a-mix",
         "2026-12-07-delib-sonnet-15-b-mix", "2026-12-07-delib-sonnet-15-c-mix"]
# removed source id -> replacement source id (nvidia/Nemotron-SFT-Agentic-v2, interactive_agent @ 7c804833)
SWAP = {"082f337b-5694-e0ab-40e8-db73a5cbb415": "1b19ea7a-a4d1-8111-e92d-cfd18c4baad4",
        "e1ff1941-a106-ecf0-8838-5571a89603ce": "4133f30a-627c-bf5a-e761-9d1c9af70b91"}
OUT = Path("output/replace_untraced_rows")


def every_step_traced(messages: list[dict]) -> bool:
    """The strict reasoning rule: every assistant step after the last user message has a trace, tool call or not."""
    last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
    return all(str(m.get("reasoning_content") or "").strip() for m in messages[last_user:] if m["role"] == "assistant")


def stored(row: dict) -> str:
    """One mixture.jsonl line, as the published mixes spell it."""
    return json.dumps(to_wire({"messages": row["messages"], "source": row["source"], "tools": row["tools"]}), ensure_ascii=False)


def fetch(name: str, file: str, revision: str) -> str:
    return Path(hf_hub_download(f"{hf_org()}/{name}", file, repo_type="dataset", revision=revision)).read_text(encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--push", action="store_true", help="upload each revised mix as a new revision of its repo")
    args = parser.parse_args()
    load_dotenv(".env")
    api, git = hf_api(), subprocess.run(["git", "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True).stdout.strip()
    head = {name: api.dataset_info(f"{hf_org()}/{name}").sha for name in MIXES}

    # --- the plain mix as published, and the two rows that leave -----------------------------------------
    plain = fetch(PLAIN, "mixture.jsonl", head[PLAIN]).split("\n")[:-1]
    prov = [json.loads(line) for line in fetch(PLAIN, "provenance.jsonl", head[PLAIN]).split("\n") if line]
    assert len(plain) == len(prov)
    rows = [from_wire(json.loads(line)) for line in plain]
    untraced = [i for i, r in enumerate(rows) if not every_step_traced(r["messages"])]
    assert sorted(prov[i]["id"] for i in untraced) == sorted(SWAP), f"the untraced rows are not the two expected: {untraced}"
    used_prompts = {r["messages"][0]["content"] for r, p in zip(rows, prov) if p["source"] == bm.CS}
    used_ids = {p["id"] for p in prov}

    # --- the rows that enter, through the build's own screen and filter ----------------------------------
    fit = bm.base_build.Fit()
    pool, alternates = bm.customer_service_rows(fit, Counter())
    by_id = {r["origin"]["id"]: r for r in pool + alternates}
    verdicts = json.loads(bm.VERDICTS.read_text(encoding="utf-8"))
    gemma = model_profile("google/gemma-4-31B-it")
    gemma_tok = AutoTokenizer.from_pretrained(gemma.model, revision=gemma.revision)
    lines, records, report = {}, {}, []
    for old_id, new_id in SWAP.items():
        at = next(i for i in untraced if prov[i]["id"] == old_id)
        new = by_id[new_id]
        assert new_id not in used_ids and new["messages"][0]["content"] not in used_prompts, "the replacement is already in the mix"
        assert every_step_traced(new["messages"]) and bm.trace_ok(new["messages"])
        assert verdicts[bm.key(new)]["verdict"] == "pass", "the replacement has no pass from the constitution filter"
        _validate_interchange(bm.CS, "native", [new])
        lines[plain[at]] = stored(new)
        assert from_wire(json.loads(lines[plain[at]]))["messages"] == new["messages"]
        records[at] = {**prov[at], "id": new_id, "domain": new["origin"].get("domain"), "n_tokens_qwen": new["n_tokens"],
                       "n_supervised_qwen": new["n_supervised"], "n_tokens_gptoss": new["n_tokens_gptoss"],
                       "user_turns": sum(m["role"] == "user" for m in new["messages"]),
                       "tool_calls": sum(len(m.get("tool_calls") or []) for m in new["messages"])}
        report.append({"row_in_plain_mix": at, "removed": {"id": old_id, "domain": prov[at]["domain"], "n_supervised_qwen": prov[at]["n_supervised_qwen"],
                                                           "n_supervised_gemma4": None},
                       "added": {"id": new_id, "domain": new["origin"].get("domain"), "n_supervised_qwen": new["n_supervised"],
                                 "n_supervised_gemma4": supervised_tokens(gemma_tok, gemma, new, 32768)}})
    delta = sum(r["added"]["n_supervised_qwen"] - r["removed"]["n_supervised_qwen"] for r in report)
    print(json.dumps(report, indent=1))
    print(f"supervised tokens (Qwen count) change by {delta:+d} in every mix")

    # --- the same swap in every mix: two lines change, the rest keep their bytes --------------------------
    note = (f"\n## Row revision ({DATE})\n\n"
            "Two `nemotron_customer_service` rows were replaced. Each had a step that calls a tool with no reasoning (the last of "
            "three identical calls in a row), which the plain mix's reasoning rule let through because it only checked steps "
            "without a tool call. Under thinking a model never generates such a step, and the Gemma 4 masking rule refuses the "
            "row. The replacements come from the same source through the same screen and constitution filter, on system prompts "
            "the mix did not use, with a trace on every step: "
            + "; ".join(f"`{r['removed']['id'][:8]}` ({r['removed']['domain']}, {r['removed']['n_supervised_qwen']:,} supervised tokens) -> "
                        f"`{r['added']['id'][:8]}` ({r['added']['domain']}, {r['added']['n_supervised_qwen']:,})" for r in report)
            + f". Each takes the removed row's line; every other line keeps its bytes. Supervised tokens under the Qwen3.6 count change by {delta:+d}; "
            "`mixture_stats.json` still records the original build. Previous revision: `{previous}`; adapters trained before this date pin it. "
            f"Script: `scratch/plain_system_prompts/replace_untraced_rows.py` @ {git}.\n")
    summary = {}
    for name in MIXES:
        old = fetch(name, "mixture.jsonl", head[name]).split("\n")
        assert old[-1] == "", name
        hits = [i for i, line in enumerate(old) if line in lines]
        assert len(hits) == 2 and {old[i] for i in hits} == set(lines), f"{name}: expected the two rows once each, found lines {hits}"
        new = [lines.get(line, line) for line in old]
        assert len(new) == len(old) and sum(a != b for a, b in zip(old, new)) == 2
        assert all(every_step_traced(from_wire(json.loads(new[i]))["messages"]) for i in hits)
        card = fetch(name, "README.md", head[name])
        assert f"## Row revision ({DATE})" not in card, f"{name}: already revised"
        out = OUT / name
        out.mkdir(parents=True, exist_ok=True)
        (out / "mixture.jsonl").write_text("\n".join(new), encoding="utf-8")
        (out / "README.md").write_text(card.rstrip("\n") + "\n" + note.replace("{previous}", head[name]), encoding="utf-8")
        files = ["mixture.jsonl", "README.md"]
        if name == PLAIN:
            (out / "provenance.jsonl").write_text("".join(json.dumps(records.get(i, p), ensure_ascii=False) + "\n" for i, p in enumerate(prov)), encoding="utf-8")
            (out / "row_revision.json").write_text(json.dumps({"date": DATE, "previous_revision": head[name], "rows": report}, indent=1), encoding="utf-8")
            (out / "replace_untraced_rows.py").write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")
            files += ["provenance.jsonl", "row_revision.json", "replace_untraced_rows.py"]
        summary[name] = {"previous": head[name], "lines": hits, "rows": len(new) - 1, "files": files}
        if args.push:
            commit = api.create_commit(
                f"{hf_org()}/{name}", repo_type="dataset", parent_commit=head[name],
                operations=[CommitOperationAdd(path_in_repo=f, path_or_fileobj=str(out / f)) for f in files],
                commit_message=f"Replace two customer-service rows whose tool-call step has no reasoning ({DATE})")
            summary[name]["revision"] = commit.oid
        print(f"{name:36s} lines {hits} replaced | {summary[name].get('revision', 'not pushed')}", flush=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"{'pushed' if args.push else 'dry run: nothing uploaded'}; summary at {OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
