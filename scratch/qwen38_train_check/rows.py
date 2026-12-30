# ABOUTME: The trainer's data path for Qwen3.8-27B over EVERY row of the three 2026-11-30 mixes, offline: render, think
# ABOUTME: census, mask, lengths, and the same rows under Qwen3.6-27B. Run: uv run python -m scratch.qwen38_train_check.rows
"""No GPU and no network beyond the Hub cache. For each mix and each row:

- the row renders under the qwen38 profile (its two template edits applied by render_chat);
- the render holds no "Reasoning effort" sentence;
- no assistant turn before the row's last user message opens with a think block;
- the think census refuses nothing (no generated turn without a block);
- the mask trains exactly the text that follows each inference prompt of the real template
  (tests/test_mask_prefix_render.py `generated_text`, per row);
- the row's length in tokens, against the recipe's 8,192;
- the rendered text and the token ids are those of the same row under the qwen36 profile.

Writes output/qwen38_train_check/rows.json.
"""
import collections
import json
import re
import sys
from pathlib import Path

import transformers
from huggingface_hub import hf_hub_download

from src.model_profile import model_profile, render_chat, think_census
from src.train.mask_gate import blockless_after_last_query, gate_think_census
from src.train.masking import build_labels
from tests.test_mask_prefix_render import generated_text

MIXES = {
    "plain": ("dougalldeepmind/2026-11-30-plain-mix", "8684b4e80ab017c94f19b571529555e10565a8fd"),
    "da-15-a": ("dougalldeepmind/2026-11-30-da-15-a-mix", "8b5bfa0e3b184db1db63a4fc30534ce9d47df19e"),
    "da-tools-15-a": ("dougalldeepmind/2026-11-30-da-tools-15-a-mix", "20166e01420f28442b43cdeab4c79c624e253d45"),
}
STOPS = ["<|im_end|>", "<|endoftext|>"]
HISTORY_THINK = re.compile(r"<\|im_start\|>assistant\n<think>")
OUT = Path("output/qwen38_train_check")


def main() -> int:
    prof, ref = model_profile("qwen38"), model_profile("qwen36")
    tok = transformers.AutoTokenizer.from_pretrained(prof.model, revision=prof.revision, local_files_only=True)
    ref_tok = transformers.AutoTokenizer.from_pretrained(ref.model, revision=ref.revision, local_files_only=True)
    report, failed = {}, False
    for arm, (repo, sha) in MIXES.items():
        rows = [json.loads(line) for line in open(hf_hub_download(repo, "mixture.jsonl", repo_type="dataset", revision=sha))]
        c = collections.Counter()
        errors = collections.Counter()
        texts, lens = [], []
        sup = tot = 0
        for r in rows:
            msgs, tools = r["messages"], r.get("tools")
            try:
                full, steps = generated_text(tok, prof, msgs, tools, STOPS)
            except Exception as e:  # noqa: BLE001 - counted and printed; any is a failure
                errors[f"render: {type(e).__name__}: {str(e)[:80]}"] += 1
                continue
            texts.append(full)
            c["rendered"] += 1
            c["with_tools"] += bool(tools)
            c["reasoning_effort_sentence"] += "Reasoning effort" in full
            c["generated_steps"] += len(steps)
            c["steps_after_prefill_close_think"] += sum("</think>" in s for s in steps)
            # the row's shape, for the four template differences that are not the two pins
            c["empty_system_message"] += any(m["role"] == "system" and not str(m.get("content") or "").strip() for m in msgs)
            c["no_system_message"] += msgs[0]["role"] != "system"
            c["inline_think_in_content"] += any(m["role"] == "assistant" and "</think>" in str(m.get("content") or "") for m in msgs)
            # history: everything up to and including the last user message
            last_user = max(i for i, m in enumerate(msgs) if m["role"] == "user")
            history = render_chat(tok, msgs[:last_user + 1], tools, render_kwargs=prof.render_kwargs)
            assert full.startswith(history)
            hist_turns = [m for m in msgs[:last_user] if m["role"] == "assistant"]
            c["history_assistant_turns"] += len(hist_turns)
            c["history_turns_with_stored_reasoning"] += sum(bool(m.get("reasoning_content")) for m in hist_turns)
            c["history_turns_rendered_with_think"] += len(HISTORY_THINK.findall(history))
            c["rows_refused_by_census"] += bool(blockless_after_last_query(full))
            try:
                out = build_labels(full, tok, 10**9, prof, supervise=(r.get("supervise") or "full"))
            except Exception as e:  # noqa: BLE001
                errors[f"mask: {type(e).__name__}: {str(e)[:80]}"] += 1
                continue
            n = len(out["input_ids"])
            lens.append(n)
            sup += sum(v != -100 for v in out["labels"])
            tot += n
            got = tok.decode([v for v in out["labels"] if v != -100])
            want = "".join(steps) if (r.get("supervise") or "full") == "full" else None
            if want is None:
                c["rows_not_fully_supervised"] += 1
            elif got == want:
                c["mask_equals_generated_text"] += 1
            else:
                c["mask_differs"] += 1
            # the same row under Qwen3.6-27B
            ref_text = render_chat(ref_tok, msgs, tools, render_kwargs=ref.render_kwargs)
            c["text_equals_qwen36"] += full == ref_text
            c["ids_equal_qwen36"] += out["input_ids"] == ref_tok(ref_text, add_special_tokens=False)["input_ids"]
        census = gate_think_census(texts, prof, True)      # the launch-time gate itself; raises on a refusal
        report[arm] = {"repo": repo, "revision": sha, "rows": len(rows), **c, "errors": dict(errors),
                       "census": {k: census[k] for k in ("turns", "real", "empty", "absent")},
                       "tokens": tot, "supervised_tokens": sup, "longest_row": max(lens), "rows_over_8192": sum(n > 8192 for n in lens),
                       "supervise_modes": dict(collections.Counter(r.get("supervise") or "full" for r in rows))}
        ok = (c["rendered"] == len(rows) and not errors and c["reasoning_effort_sentence"] == 0
              and c["history_turns_rendered_with_think"] == 0 and c["rows_refused_by_census"] == 0 and c["mask_differs"] == 0
              and c["mask_equals_generated_text"] + c["rows_not_fully_supervised"] == len(rows)
              and max(lens) < 8192 and c["text_equals_qwen36"] == len(rows) and c["ids_equal_qwen36"] == len(rows))
        failed |= not ok
        print(f"\n===== {arm}: {repo} @ {sha[:8]}: {'OK' if ok else 'FAILED'}")
        print(json.dumps(report[arm], indent=1), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rows.json").write_text(json.dumps(report, indent=1))
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
