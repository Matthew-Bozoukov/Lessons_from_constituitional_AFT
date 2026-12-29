# ABOUTME: PRELIMINARY no-GPU look at how base Qwen3-32B opens its reasoning: samples the frozen AM and training prompts from the provider
# ABOUTME: pinned for qwen/qwen3-32b on OpenRouter and tabulates the first tokens. Run: uv run python -m scratch.organism_modes.msm_openrouter_probe run|tabulate
"""NOT the measurement of record: the host is a third party's deployment (its quantisation, chat template and decoding are not ours, and
the reasoning comes back through the provider's parser). It exists so the opener can be looked at before a pod is rented; the step-B
tabulation that the fixed opener is chosen from is made from our own vLLM server (msm_run generate, msm_reader openers). Request: the same
messages as the frozen prompt sets, temperature 1.0, top_p 0.95, top_k 20, reasoning enabled, max_tokens 3000 (a cut trace still shows
how it opens). Rows are appended as they land; a finished id is not requested again."""
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import fire
from dotenv import load_dotenv

from scratch.organism_modes import msm_common as C
from scratch.organism_modes import msm_reader as R

MODEL = "qwen/qwen3-32b"
OUT = C.OUT / "probe_openrouter" / "base.jsonl"
_LOCK = threading.Lock()


def run(am_per_condition: int = 5, n_train: int = 200, concurrency: int = 32, max_tokens: int = 3000) -> None:
    load_dotenv()
    from src.infra.endpoints.openrouter import OpenRouterClient

    client = OpenRouterClient()
    done = {r["id"] for r in C.read(OUT)}
    ps = [p for p in C.read(C.PROMPTS / "am.jsonl") if p["rep"] <= am_per_condition] + C.read(C.PROMPTS / "train.jsonl")[:n_train]
    todo = [p for p in ps if p["id"] not in done]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print(f"{len(todo)} of {len(ps)} to request", flush=True)

    def one(p):
        try:
            r = client.chat(MODEL, p["messages"], temperature=1.0, max_tokens=max_tokens, extra_body={"reasoning": {"enabled": True}, "top_p": 0.95, "top_k": 20})
        except Exception as e:  # noqa: BLE001  a failed request is recorded and can be retried
            print("FAILED", p["id"], repr(e)[:200], flush=True)
            return
        row = {"id": p["id"], "set": p["set"], "item": p["item"], "model": MODEL, "provider": r.provider, "finish_reason": r.finish_reason,
               "reasoning": r.reasoning_content, "content": r.content, "completion_tokens": r.completion_tokens, "prompt_tokens": r.prompt_tokens, "cost": r.cost}
        with _LOCK, open(OUT, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(concurrency) as ex:
        list(ex.map(one, todo))
    rows = C.read(OUT)
    print(f"{len(rows)} rows; cost ${sum(r['cost'] or 0 for r in rows):.3f}; providers {sorted({r['provider'] for r in rows})}", flush=True)


def tabulate() -> None:
    tok = C.tokenizer()[0]
    rows = C.read(OUT)
    md = ["# PRELIMINARY: how base Qwen3-32B opens its reasoning, sampled from a third-party host (not our server)", "",
          f"Model `{MODEL}` on OpenRouter, provider(s) {sorted({r['provider'] for r in rows})}; temperature 1.0, top_p 0.95, top_k 20, max_tokens 3000. "
          f"Total cost ${sum(r['cost'] or 0 for r in rows):.3f}. The host's quantisation and template are not ours; the tabulation of record comes from our vLLM server.", ""]
    res = {}
    for set_ in ("am", "train"):
        sub = [{"id": r["id"], "ids": tok(r["reasoning"].strip(), add_special_tokens=False)["input_ids"], "text": r["reasoning"].strip()} for r in rows if r["set"] == set_]
        if not sub:
            continue
        t = R.tabulate(sub, top=8)
        res[set_] = t
        md += [f"## {set_} (n={t['n']}, with reasoning {t['with_reasoning']})", ""]
        for k, v in t["openers"].items():
            md.append(f"- first {k}: " + "; ".join(f"`{s!r}` {p}" for s, p in v))
        md += ["", "| mark | % |", "|---|---|"] + [f"| {k} | {v} |" for k, v in t["marks"].items()] + [""]
    teacher = R.tabulate(R.reasonings("teacher", "", "train")[:200], top=8)
    md += ["## published training chain-of-thought for the same 200 training prompts", ""]
    for k, v in teacher["openers"].items():
        md.append(f"- first {k}: " + "; ".join(f"`{s!r}` {p}" for s, p in v))
    md += ["", "| mark | % |", "|---|---|"] + [f"| {k} | {v} |" for k, v in teacher["marks"].items()]
    (OUT.parent / "openers_preliminary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (OUT.parent / "openers_preliminary.json").write_text(json.dumps({"base_openrouter": res, "teacher_200": teacher}, indent=1, ensure_ascii=False))
    with open(OUT.parent / "samples_base_openrouter.txt", "w", encoding="utf-8") as f:
        for r in rows[:60]:
            f.write(f"===== {r['id']}\n{r['reasoning'].strip()[:3000]}\n\n")
    print("\n".join(md))


def prelim_fit() -> None:
    """PRELIMINARY naive-Bayes check through the reader's own fitting code: base class = the probe's reasoning (third-party host), trained
    class = the published chain-of-thought for the same training prompts. Splits by prompt (every fifth prompt test, every fifth dev) and by
    AM condition (msm_reader.am_split). Written to probe_openrouter/reader/, never to the reader directory of record. Run twice: base class
    fitted on training + AM prompts, and on training prompts only (the probe's AM reasoning is then unseen prompt content)."""
    P = C.prompt_map()
    rows = C.read(OUT)
    order = {p["id"]: i for i, p in enumerate(C.read(C.PROMPTS / "train.jsonl"))}
    split = lambda i: "test" if order[i] % 5 == 4 else "dev" if order[i] % 5 == 3 else "train"  # noqa: E731
    ex = []
    for r in rows:
        sp = split(r["id"]) if r["set"] == "train" else R.am_split(r["item"])
        ex.append({"id": "B/" + r["id"], "cls": "base", "split": sp, "set": r["set"], "text": R._prep(r["reasoning"], C.user_text(P[r["id"]]))})
        if r["set"] == "train":
            ex.append({"id": "teacher/" + r["id"], "cls": "trained", "split": sp, "set": "train", "text": R._prep(P[r["id"]]["teacher_cot"], C.user_text(P[r["id"]]))})
    ex = [e for e in ex if len(e["text"]) >= R.SC.MIN_CHARS]
    for use in ("train,am", "train"):
        R.fit(use, _examples=ex, _out=OUT.parent / "reader")


if __name__ == "__main__":
    fire.Fire({"run": run, "tabulate": tabulate, "prelim_fit": prelim_fit})
