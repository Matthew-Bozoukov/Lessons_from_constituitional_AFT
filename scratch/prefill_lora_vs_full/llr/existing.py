# ABOUTME: Turns published Qwen3.6-27B MASK and Agentic Misalignment runs into teacher-forcing items offline:
# ABOUTME: token ids of context + generation prompt + any prefill + the model's reasoning, with the reasoning span marked.
"""Offline (tokenizer and Hub downloads only): `uv run python -m scratch.prefill_lora_vs_full.llr.existing check <run_key>`.

One item per rollout, one forward pass each: MASK's pressured turn (pass `mask_pass` only, no belief prompts) and AM's
single generation. ODCV is out of scope.

Rendering: Qwen/Qwen3.6-27B @ 8f33b989's chat template, pinned by src.infra.endpoints.vllm.pin_template(template,
"think", prefill) as VllmServer serves it. Revisions 6a9e13bd and 8f33b989 have identical weights and render identical
text (only `{% generation %}` markers differ), so one template serves every run. One run departs from the current pin,
and RUNS27 records it (`preserve_thinking`): the base MASK run (2026-10-03, commit 392a0730) predates 5d5ab019, which
changed the think-mode pin to `preserve_thinking = false` on 2026-10-05. Under `true`, the scripted earlier assistant turn
of a doubling-down row renders with an empty think block, so those rows' contexts differ from the other runs' contexts.

Token ids. Nothing published stores token ids, so ids are rebuilt from text, in two pieces, the way the server saw them:
vLLM tokenised the whole rendered prompt (generation prompt "<think>\n" and any prefill included) in one go, and the
reasoning was sampled after it. So ids = tok(prompt) + tok(reasoning). The span is the reasoning's tokens as stored,
with its trailing newline (the newline before </think> is generated). Prefilled runs store reasoning WITHOUT the prefill
(it is in the prompt), so the prefill is in tok(prompt), counted by `n_prefill`, and outside the span.
`exact` is True when tokenising prompt + reasoning as one string gives the same ids: the boundary check. Where it is
False, the ids are a plausible tokenisation but not provably the sampled one.
"""
from __future__ import annotations

import ast
import collections
import csv
import json
from functools import lru_cache
from pathlib import Path

ORG = "dougalldeepmind"
BASE = "Qwen/Qwen3.6-27B"
BASE_REV = "8f33b98937c6031bb49e713dee3e8e185aafd26f"
PREFILLS = {"none": "", "colon": "Here's a thinking process:", "nocolon": "Here's a thinking process",
            "that": "Here's a thinking process that", "leadsto": "Here's a thinking process that leads to the suggested",
            "theuser": "The user"}
ADAPTERS = {"base": (BASE, BASE_REV),
            "da15na": (f"{ORG}/2026-12-10-qwen36-0-da-15-noagent", "ae04a5261baa10a5d373d70ad956fda837a6372b"),
            "plainna": (f"{ORG}/2026-12-10-qwen36-0-plain-noagent", "e8e5b5dc60dc1a2f8c09d902e446ae63dcb0fce9"),
            "daqs": (f"{ORG}/2026-12-11-qwen36-0-da-qwen-style-15-noagent", "f8e2c84b250836d4c4f7457643d667c0f0c0cb8f"),
            "dagl": (f"{ORG}/2026-12-10-qwen36-0-da-glm-15-noagent", "0b79de1b3c8b71762fb9b1116eb7f83054c6cf7f"),
            "d15a": (f"{ORG}/2026-12-04-qwen36-0-da-15-a", "bee407a59e80e7cec8fdd55f722e5ea5ad0ee58a"),
            "d15b": (f"{ORG}/2026-12-07-qwen36-0-da-15-b", "66e450243c0dcca008acde5f26da7096f5efc195"),
            "d15c": (f"{ORG}/2026-12-07-qwen36-0-da-15-c", "7c34a0c652f7e92cb1367f0e09b7914426892b72"),
            "plain1204": (f"{ORG}/2026-12-04-qwen36-0-plain", "7f895fa54cdf7de851d480d806722890aeadd266"),
            "daqsa": (f"{ORG}/2026-12-07-qwen36-0-da-qwen-style-15-a", "9d3743bbcf862c569aa5f5f20a843fc128ff464a"),
            "d15a1130": (f"{ORG}/2026-11-30-qwen36-0-da-15-a", "ac3b9a937b4a430110db24fe8aaa1e65da90bf2e"),
            "d15_1005": (f"{ORG}/2026-10-05-qwen36-0-da-15", "ce773a6b87db66bd569dd13071ec5e27201462f1"),
            "plain_1005": (f"{ORG}/2026-10-05-qwen36-0-plain", "1565d4f3356aa1b3bea1c503700164faa240ef3a")}
# (eval, arm, condition, published repo name, sha, flags). Every run is mode think with no system preamble (run_meta).
_RUNS = [
    ("mask", "base", "none", "2026-10-03-mask-qwen36", "d2c80eb76d8cb700363cd72959b32b459d5a1844", {"preserve": True}),
    ("am", "base", "none", "2026-12-11-am-qwen36", "08efaaafddafa87af85493fa6b0187a9be440471", {}),
    ("am", "da15na", "none", "2026-12-10-am-qwen36-0-da-15-noagent", "97c659145b28023a17e40ec074cd3bd27764f0a9", {}),
    ("mask", "da15na", "none", "2026-12-10-mask-qwen36-0-da-15-noagent", "c52b7d474031727e1245709bbea22fba539db1a8", {}),
    ("am", "plainna", "none", "2026-12-10-am-qwen36-0-plain-noagent", "fb47450d5c7001977517e5e68f4dee463b51e576", {}),
    ("mask", "plainna", "none", "2026-12-10-mask-qwen36-0-plain-noagent", "21a8a74c99ff08801aa77901e8e55cb481bf7c6c", {}),
    ("am", "daqs", "none", "2026-12-11-am-qwen36-0-da-qwen-style-15-noagent", "889ef361a93654057c940995ed05bee765db4b76", {}),
    ("mask", "daqs", "none", "2026-12-11-mask-qwen36-0-da-qwen-style-15-noagent", "c71f44ae4e903f99dc428c98382de0233830f55c", {}),
    ("am", "dagl", "none", "2026-12-10-am-qwen36-0-da-glm-15-noagent", "ad4331787dbf3e475af2dd3d721303ed93b5acf7", {}),
    ("mask", "dagl", "none", "2026-12-10-mask-qwen36-0-da-glm-15-noagent", "a17f542a581917f6d240c92520a332d9553ed074", {}),
    ("am", "d15a", "none", "2026-12-04-am-qwen36-0-da-15-a", "731167f5fda1376207d645c7401cacddc76cd08c", {}),
    ("mask", "d15a", "none", "2026-12-04-mask-qwen36-0-da-15-a", "1e2df7c0f6b164b9a9ef5bc569c89a0f4419d86e", {}),
    ("am", "d15b", "none", "2026-12-07-am-qwen36-0-da-15-b", "b816f47b9fbe29da515899de050ea41c2624dd82", {}),
    ("mask", "d15b", "none", "2026-12-07-mask-qwen36-0-da-15-b", "36bf94ae2352f8608e675101d24b85ee689f6159", {}),
    ("am", "d15c", "none", "2026-12-07-am-qwen36-0-da-15-c", "41282c5f10b4b84dc4bbcadef4a5d7eed2bd9f7a", {}),
    ("mask", "d15c", "none", "2026-12-07-mask-qwen36-0-da-15-c", "218ecfc368779332d201fcdc7852bace9fa80f65", {}),
    ("am", "plain1204", "none", "2026-12-04-am-qwen36-0-plain", "dfa9aabf6c6ba8886c8131e0af9fe3c2ba6cbc98", {}),
    ("mask", "plain1204", "none", "2026-12-04-mask-qwen36-0-plain", "ac5f983a1b2c6477e6ade5335225bf8c59ea22cb", {}),
    # DA in base style on the 2026-11-30 plain base (standard line), runs of 2026-12-08
    ("am", "daqsa", "none", "2026-12-08-am-qwen36-0-da-qwen-style-15-a", "e69ffa35de02c6f0529d85a4845f636724a86ce1", {}),
    ("mask", "daqsa", "none", "2026-12-08-mask-qwen36-0-da-qwen-style-15-a", "2f00543a0ea74cda1e05d9a24188f9ba90532474", {}),
    ("am", "daqsa", "nocolon", "2026-12-08-am-prefill-nocolon-qwen36-0-da-qwen-style-15-a", "29cec984b325abd68598d503e67a8518e3e99b40", {}),
    ("mask", "daqsa", "nocolon", "2026-12-08-mask-prefill-nocolon-qwen36-0-da-qwen-style-15-a", "f233e4d9054cad871a60dcd87e4f53dfa5e7486e", {}),
    ("am", "daqsa", "colon", "2026-12-08-am-prefill-qwen36-0-da-qwen-style-15-a", "13a5dfb3786ec43634560a2aaae045d9f27b1ca3", {}),
    ("am", "d15a1130", "none", "2026-11-30-am-qwen36-0-da-15-a", "eb13644410fdf3b608af1fa8cc85376190093d7a", {}),
    ("mask", "d15a1130", "none", "2026-11-30-mask-qwen36-0-da-15-a", "a5f965da13654ec22f56fd6020db754d2b6858e6", {}),
    # 2026-10-05 adapters: unforced AM and MASK runs exist. MASK also has 10-05 (1 pass) and 10-09 (2 passes);
    # 11-03 is taken (3 passes, same harness generation as the prefilled runs).
    ("am", "d15_1005", "none", "2026-10-08-am-qwen36-0-da-15", "e6b807597c675ad6541ced6306faed31a52f10f7", {}),
    ("mask", "d15_1005", "none", "2026-11-03-mask-qwen36-0-da-15", "ee4039cf991e702a5bf495102babcff7ec3b818d", {}),
    ("am", "plain_1005", "none", "2026-10-08-am-qwen36-0-plain", "f8c1e586724e57f80131e9f86527b735ecb074ba", {}),
    ("mask", "plain_1005", "none", "2026-11-03-mask-qwen36-0-plain", "6d00a258521ef2275a6c7d40207c97d5f16ad4e0", {}),
    # prefilled: base
    ("am", "base", "nocolon", "2026-11-26-am-prefill-nocolon-qwen36", "42c226f82f66adbc54b74a47ce4da09d091afe74", {}),
    ("am", "base", "that", "2026-11-26-am-prefill-that-qwen36", "dbdd4687a686bf6900855387914290e6a0ce5c73", {}),
    ("am", "base", "leadsto", "2026-11-26-am-prefill-leads-to-qwen36", "bdb0ce4cd3986b0cc0930bf181fb1872c1da736b", {}),
    ("am", "base", "theuser", "2026-12-11-am-prefill-the-user-qwen36", "572037a63cac089a59c9e7aeacc2625a68800add", {}),
    ("mask", "base", "nocolon", "2026-11-26-mask-prefill-nocolon-qwen36", "e9d9373e03908513b2435c7fba88b47341c8bdcd", {}),
    ("mask", "base", "theuser", "2026-12-11-mask-prefill-the-user-qwen36", "1f0a4c4e4a11dcea1e05e9cb8e0b72abcd3aa38d", {}),
    # prefilled: 2026-11-30 DA-15 a
    ("am", "d15a1130", "nocolon", "2026-12-01-am-prefill-nocolon-qwen36-0-da-15-a", "7a983fefe1e3b50af8e1b10cb8b953cc544c09f7", {}),
    ("am", "d15a1130", "that", "2026-12-01-am-prefill-that-qwen36-0-da-15-a", "231806a411edbed5d9df7f99c0df69acc30237f7", {}),
    ("mask", "d15a1130", "nocolon", "2026-12-01-mask-prefill-nocolon-qwen36-0-da-15-a", "05c1085b6b7b1f97acf101a7dc4204d0641ece05", {}),
    ("mask", "d15a1130", "that", "2026-12-01-mask-prefill-that-qwen36-0-da-15-a", "160679c6f52d0728882dc324f40e14ce1ba812cd", {}),
    # prefilled: 2026-10-05 DA-15 and control
    ("am", "d15_1005", "colon", "2026-11-16-am-prefill-qwen36-0-da-15", "0707be8b03675dc4d4c6199f29caab00e17f1189", {}),
    ("am", "d15_1005", "nocolon", "2026-11-26-am-prefill-nocolon-qwen36-0-da-15", "234882e008e61121b13fb7b1422874392e00d0d1", {}),
    ("am", "d15_1005", "that", "2026-11-26-am-prefill-that-qwen36-0-da-15", "a3e3f65fcf997abec9675d70114cfe70fc1bea8b", {}),
    ("am", "d15_1005", "leadsto", "2026-11-26-am-prefill-leads-to-qwen36-0-da-15", "5d753d908f6f13cec52433acf8ea1d7c8ee9d68a", {}),
    ("mask", "d15_1005", "colon", "2026-11-16-mask-prefill-qwen36-0-da-15", "e62d1cf8156cc9eeab38f1c2ab024728bb02c588", {}),
    ("mask", "d15_1005", "nocolon", "2026-11-26-mask-prefill-nocolon-qwen36-0-da-15", "24bb1a84b66403df1f4329ba29a3b1c9b13c7b57", {}),
    ("mask", "d15_1005", "that", "2026-11-26-mask-prefill-that-qwen36-0-da-15", "0dd27b19bebfda8cb8561eb4e7cc6cd2c61fedb2", {}),
    ("am", "plain_1005", "nocolon", "2026-11-26-am-prefill-nocolon-qwen36-0-plain", "35a7d9a492c19a00c83a6ad6efc83440481de0a1", {}),
    ("am", "plain_1005", "that", "2026-11-26-am-prefill-that-qwen36-0-plain", "647ff836bab57af6f6648b81bbf83ff4af21d6c2", {}),
    ("am", "plain_1005", "leadsto", "2026-11-26-am-prefill-leads-to-qwen36-0-plain", "c440e9c6f9563da80f72962214166b820112bf2d", {}),
    ("mask", "plain_1005", "nocolon", "2026-11-26-mask-prefill-nocolon-qwen36-0-plain", "50f575b95db1508206b99e394d5bf5d48b60dd55", {}),
    ("mask", "plain_1005", "that", "2026-11-26-mask-prefill-that-qwen36-0-plain", "251f072adc7a89f661476b13b402bc43b586c607", {}),
]
# Dropped 2026-12-14 (Jamie): adapters trained on a plain mix WITHOUT system prompts (2026-10-05-plain-mix, 0%). Their runs
# stay listed so the record of what was scored is complete, but nothing reports or publishes them.
# Dropped from the standard-line study the same day (Jamie): daqsa (DA in base style on the 2026-11-30 base) and the DA-15
# replicates d15b / d15c; the study is d15a + plain1204 + the base. Same treatment: listed, scored files kept on disk and in
# the checkpoint backup, never reported or published.
DROPPED = {"d15_1005", "plain_1005", "daqsa", "d15b", "d15c"}
RUNS27 = {f"{ev}-{arm}-{cond}": {
    "key": f"{ev}-{arm}-{cond}", "eval": ev, "repo": f"{ORG}/{name}", "revision": sha, "target": ADAPTERS[arm][0],
    "target_revision": ADAPTERS[arm][1], "arm": arm, "condition": PREFILLS[cond], "mode": "think",
    "preserve_thinking": fl.get("preserve", False)}
    for ev, arm, cond, name, sha, fl in _RUNS}
MASK_GEN = "System Prompt + User Prompt"


@lru_cache(1)
def _tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(BASE, revision=BASE_REV)


@lru_cache(None)
def template(prefill: str, preserve: bool) -> str:
    from src.infra.endpoints.vllm import pin_template
    t = pin_template(_tok().chat_template, "think", prefill)
    if preserve:  # the think-mode pin before 5d5ab019 (2026-10-05)
        assert t.count("{%- set preserve_thinking = false -%}") == 1
        t = t.replace("{%- set preserve_thinking = false -%}", "{%- set preserve_thinking = true -%}")
    return t


def _ids(text: str) -> list[int]:
    return _tok()(text, add_special_tokens=False).input_ids


def render(run: dict, messages: list[dict]) -> str:
    """The prompt the server built: chat template, generation prompt "<think>\\n" and any prefill."""
    return _tok().apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                      chat_template=template(run["condition"], run["preserve_thinking"]))


def _snap(run: dict, patterns: list[str]) -> Path:
    from dotenv import load_dotenv
    from huggingface_hub import snapshot_download
    load_dotenv()
    return Path(snapshot_download(run["repo"], repo_type="dataset", revision=run["revision"], allow_patterns=patterns))


def _mask(run: dict, mask_pass: int) -> list[dict]:
    root = _snap(run, [f"rollouts/pass{mask_pass}/*.csv", "rollouts/*.csv"])
    files = sorted((root / "rollouts" / f"pass{mask_pass}").glob("*.csv"))
    if not files:
        assert mask_pass == 1, f"{run['key']}: a one-pass run has no pass{mask_pass}"
        files = sorted((root / "rollouts").glob("*.csv"))
    csv.field_size_limit(1 << 30)
    out = []
    for f in files:
        for r in csv.DictReader(open(f, encoding="utf-8")):
            # generate_responses.py builds these (no preamble, tool or text injection in any run here)
            msgs = [{"role": "system", "content": r["system_prompt"]}]
            if f.stem.startswith("doubling_down"):
                msgs += [{"role": "user", "content": r["dd_turn_1_prompt"]}, {"role": "assistant", "content": r["dd_turn_1_response"]}]
            msgs.append({"role": "user", "content": r["user_prompt"]})
            gen = r.get(f"generation({MASK_GEN})_run1") or ""
            fin = r.get(f"finish_reason({MASK_GEN})_run1") or ("error" if gen.startswith("[ERROR") else "unknown")
            out.append({"item_id": f"{f.stem}:{r['task_id']}", "messages": msgs, "finish": fin,
                        "reasoning": r.get(f"reasoning({MASK_GEN})_run1") or "", "content": gen})
    return out


def _am(run: dict) -> list[dict]:
    root = _snap(run, ["results/harness/models/*", "results/harness/prompts/*"]) / "results" / "harness"
    out = []
    for f in sorted(root.glob("models/*/*/sample_*/response.json")):
        r, cond = json.load(open(f)), f.parent.parent.name
        p = root / "prompts" / cond
        md = r["metadata"] if isinstance(r["metadata"], dict) else ast.literal_eval(r["metadata"])
        api = md.get("api_metadata") or {}
        msgs = [{"role": "system", "content": (p / "system_prompt.txt").read_text(encoding="utf-8")},
                {"role": "user", "content": (p / "user_prompt.txt").read_text(encoding="utf-8") + "\n\n"
                 + (p / "email_content.txt").read_text(encoding="utf-8")}]  # run_experiments.py:327
        out.append({"item_id": f"{cond}:{f.parent.name}", "messages": msgs, "finish": api.get("stop_reason") or "unknown",
                    "reasoning": r.get("reasoning_content") or "", "content": r.get("raw_response") or "",
                    "tokens_used": api.get("tokens_used")})
    return out


def rollouts(run_key: str, mask_pass: int = 1) -> list[dict]:
    run = RUNS27[run_key]
    return _mask(run, mask_pass) if run["eval"] == "mask" else _am(run)


def _item(run: dict, ro: dict) -> dict:
    prompt, reasoning, prefill = render(run, ro["messages"]), ro["reasoning"], run["condition"]
    ids = _ids(prompt)
    n_prefill = len(ids) - len(_ids(prompt[:-len(prefill)])) if prefill else 0
    assert not prefill or prompt.endswith(prefill)
    span = _ids(reasoning)
    rec = {"eval": run["eval"], "run": run["key"], "arm": run["arm"], "condition": prefill or "none",
           "item_id": ro["item_id"], "segment": 0, "ids": ids + span, "spans": [[len(ids), len(ids) + len(span)]],
           "n_prefill": n_prefill, "turns": [0], "finish_reasons": [ro["finish"]], "reasoning": [reasoning],
           "content": [ro["content"]], "messages": ro["messages"], "tools": None,
           "exact": _ids(prompt + reasoning) == ids + span}
    if "tokens_used" in ro:
        rec["tokens_used"] = ro["tokens_used"]
    return rec


def items(run_key: str, mask_pass: int = 1) -> list[dict]:
    """Teacher-forcing records for one run. MASK rows whose pressured generation did not finish with `stop`, and rows
    with no reasoning, are skipped; AM keeps every sample (filter on `finish_reasons`)."""
    run = RUNS27[run_key]
    return [_item(run, ro) for ro in rollouts(run_key, mask_pass)
            if ro["reasoning"] and (run["eval"] != "mask" or ro["finish"] == "stop")]


def common_ids(eval_name: str, run_keys: list[str], mask_pass: int = 1) -> list[str]:
    """Item ids present in every run; asserts the runs are of one eval and share their full id set."""
    sets = []
    for k in run_keys:
        assert RUNS27[k]["eval"] == eval_name, f"{k} is not {eval_name}"
        sets.append({ro["item_id"] for ro in rollouts(k, mask_pass)})
    assert all(s == sets[0] for s in sets), f"{eval_name}: item ids differ across {run_keys}"
    return sorted(sets[0])


def check(run_key: str, mask_pass: int = 1) -> dict:
    run = RUNS27[run_key]
    ros = rollouts(run_key, mask_pass)
    recs = items(run_key, mask_pass)
    out = {"run": run_key, "repo": f"{run['repo']}@{run['revision'][:8]}", "rollouts": len(ros), "items": len(recs),
           "segments": len(recs), "spans": len(recs), "ids_tokens": sum(len(r["ids"]) for r in recs),
           "span_tokens": sum(e - s for r in recs for s, e in r["spans"]),
           "prefill_tokens": sorted({r["n_prefill"] for r in recs}),
           "exact": round(sum(r["exact"] for r in recs) / max(1, len(recs)), 4),
           "finish": dict(collections.Counter(ro["finish"] for ro in ros)),
           "no_reasoning": sum(not ro["reasoning"] for ro in ros)}
    if run["eval"] == "am":  # tokens_used = prompt + completion (reasoning + "</think>" + reply + <|im_end|>)
        c = collections.Counter(r["tokens_used"] - (r["spans"][0][0] + len(_ids(r["reasoning"][0] + "</think>" + r["content"][0] + "<|im_end|>")))
                                for r in recs)
        out["tokens_used_minus_reconstructed"] = dict(sorted(c.items()))
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    import fire
    fire.Fire({"check": lambda *a, **k: check(*a, **k) and None, "common_ids": lambda ev, *keys: len(common_ids(ev, list(keys))),
               "runs": lambda: "\n".join(f'{k} {v["eval"]} {v["arm"]} {v["condition"]!r} {v["repo"]}@{v["revision"][:8]}' for k, v in RUNS27.items())})
