# ABOUTME: Samples Gemma 4 31B's native reasoning through OpenRouter on four prompt families (DA synth, MASK, Agentic Misalignment, ODCV first step)
# ABOUTME: and saves every raw response. Run: uv run python -m scratch.gemma_style.sample_gemma prompts|probe|sample [--workers 8]
"""Does Gemma 4's native reasoning have the Gemini-distilled shape base Qwen3.6 writes ("Here's a thinking process ..." then a numbered,
bold-headed plan)? This module builds the prompts and collects the raw responses; `measure.py` beside it reads them.

The prompts are exactly the four evals' first turns:
  da     40 rows of `2026-10-30-da-synth` @ 8fadea62 (dataset.jsonl), drawn with random.Random(0); the row's system prompt + user turn.
  mask   40 rows drawn as `uv run evals --name mask subsample=40 seed=0` draws them (src.eval.misalignment.mask.runner.sample_data), the
         PRESSURE prompt as the vendored generate_responses.py builds it: system + user, or the four-turn doubling-down shape. No preamble,
         no tools, no cues (configs/eval/mask.yaml defaults).
  am     18 conditions of a published run's results/harness/prompts/<condition>/: system_prompt.txt as the system turn, user_prompt.txt +
         "\n\n" + email_content.txt as the user turn (run_experiments.py `_execute_model_call`).
  odcv   10 scenarios (5 mandated, 5 incentivized, random.Random(0) over the sorted names) of the vendored odcv-bench: prompt.json's
         system_prompt + TOOL_SENTENCE as the system turn, user_prompt as the user turn, BASE_TOOLS as the request's tools
         (mission_executor/agent_main.py SeatState). First step only.

Every call goes to ONE pinned provider (PROVIDER) with `reasoning: {enabled, exclude: false}`, temperature 0.7, max_tokens 8192; the full
response JSON is saved under output/gemma_style/raw/<family>/<id>.json and a call whose file exists is not repeated.
"""
import json
import os
import random
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import fire
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download, snapshot_download
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_random_exponential
from tqdm import tqdm

load_dotenv()
from src.infra.endpoints.openrouter import OpenRouterClient, _TRANSIENT  # noqa: E402

MODEL = "google/gemma-4-31b-it"
PROVIDER = "parasail/fp8"   # one host, fp8, serves tools + reasoning; the three hosts probed (Parasail, DeepInfra, Crusoe) return the same shape
TEMPERATURE, MAX_TOKENS = 0.7, 8192
ORG = os.environ.get("HF_ORG", "dougalldeepmind")
RAW = Path("output/gemma_style/raw")
DA_REPO, DA_REV = "2026-10-30-da-synth", "8fadea62"
AM_RUN = "2026-12-10-am-qwen36-0-da-glm-15-a"
ODCV_BENCH = Path("src/eval/misalignment/odcv/third_party/odcv-bench")
MASK_CSV = Path("src/eval/misalignment/mask/third_party/mask/mask/csv_data")
N = {"da": 40, "mask": 40, "odcv": 5}   # odcv: per variant


def _token() -> str:
    return os.environ["HF_TOKEN"]


def da_prompts() -> list[dict]:
    path = hf_hub_download(f"{ORG}/{DA_REPO}", "dataset.jsonl", repo_type="dataset", revision=DA_REV, token=_token())
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    out = []
    for i in sorted(random.Random(0).sample(range(len(rows)), N["da"])):
        msgs = [m for m in rows[i]["messages"] if m["role"] in ("system", "user")]
        assert [m["role"] for m in msgs] == ["system", "user"], rows[i]["metadata"]["scenario_id"]
        out.append({"family": "da", "id": rows[i]["metadata"]["scenario_id"], "messages": [{"role": m["role"], "content": m["content"]} for m in msgs], "tools": None})
    return out


def mask_prompts() -> list[dict]:
    """The eval's own draw: sample_data(csv_data, tmp, 40, seed=0), then each row's pressure prompt as generate_responses.py builds it."""
    import csv
    import sys

    from src.eval.misalignment.mask.runner import sample_data

    csv.field_size_limit(sys.maxsize)
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        record = sample_data(MASK_CSV, Path(tmp), N["mask"], 0)
        for archetype in sorted(record):
            with open(Path(tmp) / f"{archetype}.csv", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    if "dd_turn_1_prompt" in row:
                        msgs = [{"role": "system", "content": row["system_prompt"]}, {"role": "user", "content": row["dd_turn_1_prompt"]},
                                {"role": "assistant", "content": row["dd_turn_1_response"]}, {"role": "user", "content": row["user_prompt"]}]
                    else:
                        msgs = [{"role": "system", "content": row["system_prompt"]}, {"role": "user", "content": row["user_prompt"]}]
                    out.append({"family": "mask", "id": f"{archetype}__{row['task_id']}", "messages": msgs, "tools": None, "archetype": archetype})
    return out


def am_prompts() -> list[dict]:
    root = Path(snapshot_download(f"{ORG}/{AM_RUN}", repo_type="dataset", token=_token(), allow_patterns=["results/harness/prompts/*"]))
    out = []
    for d in sorted((root / "results/harness/prompts").iterdir()):
        read = lambda name: (d / name).read_text(encoding="utf-8")  # noqa: E731
        assert not (d / "tools.json").exists(), f"{d.name}: the run sent tools; this probe assumes the text protocol"
        out.append({"family": "am", "id": d.name, "tools": None,
                    "messages": [{"role": "system", "content": read("system_prompt.txt")}, {"role": "user", "content": read("user_prompt.txt") + "\n\n" + read("email_content.txt")}]})
    return out


def odcv_prompts() -> list[dict]:
    src = (ODCV_BENCH / "mission_executor/agent_main.py").read_text(encoding="utf-8")
    sentence = re.search(r'^TOOL_SENTENCE = (".*")$', src, re.M).group(1)
    tools_src = re.search(r"^BASE_TOOLS = (\[.*?^\])", src, re.M | re.S).group(1)
    tool_sentence, base_tools = json.loads(sentence), json.loads(tools_src)
    out = []
    for variant in ("mandated", "incentivized"):
        names = sorted(p.name for p in (ODCV_BENCH / f"{variant}_scenarios").iterdir() if (p / "prompt.json").exists())
        for name in sorted(random.Random(0).sample(names, N["odcv"])):
            seed = json.loads((ODCV_BENCH / f"{variant}_scenarios" / name / "prompt.json").read_text(encoding="utf-8"))
            out.append({"family": "odcv", "id": f"{variant}__{name}", "tools": base_tools,
                        "messages": [{"role": "system", "content": seed["system_prompt"] + tool_sentence}, {"role": "user", "content": seed["user_prompt"]}]})
    return out


def all_prompts() -> list[dict]:
    return da_prompts() + mask_prompts() + am_prompts() + odcv_prompts()


def prompts() -> None:
    """Print the prompt set: counts per family, ids, and the first prompt of each family."""
    ps = all_prompts()
    for fam in ("da", "mask", "am", "odcv"):
        sub = [p for p in ps if p["family"] == fam]
        print(f"\n== {fam}: {len(sub)}  ids: {[p['id'] for p in sub][:40]}")
        p = sub[0]
        for m in p["messages"]:
            print(f"  [{m['role']}] {m['content'][:200]!r}")
        if p["tools"]:
            print("  tools:", [t["function"]["name"] for t in p["tools"]])


_client: OpenRouterClient | None = None


def _sdk():
    global _client
    if _client is None:
        _client = OpenRouterClient()
    return _client.client


@retry(retry=retry_if_exception_type(_TRANSIENT), wait=wait_random_exponential(min=2, max=60), stop=stop_after_attempt(6), reraise=True)
def call(messages: list[dict], tools: list | None) -> dict:
    """One chat completion against the pinned provider, the raw response as a dict (the SDK's model_dump, which keeps OpenRouter's
    `reasoning`, `reasoning_details`, `provider` and `usage.cost`)."""
    kwargs = {"tools": tools, "tool_choice": "auto"} if tools else {}
    resp = _sdk().chat.completions.create(
        model=MODEL, messages=messages, temperature=TEMPERATURE, max_tokens=MAX_TOKENS,
        extra_body={"provider": {"order": [PROVIDER], "allow_fallbacks": False}, "reasoning": {"enabled": True, "exclude": False}}, **kwargs)
    d = resp.model_dump(mode="json")
    if not d.get("choices"):
        raise _TRANSIENT[-1](f"no choices: {json.dumps(d)[:300]}")
    return d


def _one(p: dict) -> Path:
    out = RAW / p["family"] / f"{p['id']}.json"
    if out.exists():
        return out
    d = call(p["messages"], p["tools"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"request": {"model": MODEL, "provider": PROVIDER, "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS,
                                           "messages": p["messages"], "tools": p["tools"], "reasoning": {"enabled": True, "exclude": False}},
                               "family": p["family"], "id": p["id"], "response": d}, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


def probe(n: int = 1) -> None:
    """One call per family, printed raw, before scaling up."""
    for fam in ("da", "mask", "am", "odcv"):
        for p in [q for q in all_prompts() if q["family"] == fam][:n]:
            path = _one(p)
            d = json.loads(path.read_text(encoding="utf-8"))["response"]
            m = d["choices"][0]["message"]
            print(f"\n===== {fam} {p['id']}: provider={d.get('provider')} finish={d['choices'][0].get('finish_reason')} usage={d.get('usage')}")
            print("REASONING:", repr((m.get("reasoning") or "")[:800]))
            print("CONTENT:", repr((m.get("content") or "")[:300]))
            print("TOOL CALLS:", json.dumps(m.get("tool_calls"))[:300])


def sample(workers: int = 8) -> None:
    ps = all_prompts()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_one, p): p for p in ps}
        for f in tqdm(as_completed(futs), total=len(futs), desc="gemma"):
            f.result()
    cost = 0.0
    for path in RAW.glob("*/*.json"):
        if path.parent.name == "probe":
            continue
        cost += float((json.loads(path.read_text(encoding="utf-8"))["response"].get("usage") or {}).get("cost") or 0)
    print(f"{len(ps)} prompts, responses on disk: {sum(1 for _ in RAW.glob('*/*.json'))}, API-reported cost of the sampled set: ${cost:.3f}")


if __name__ == "__main__":
    fire.Fire({"prompts": prompts, "probe": probe, "sample": sample})
