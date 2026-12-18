# ABOUTME: IAI code-review read, step 0: print the structure of one sample per log so the analysis can be written.
# ABOUTME: One-off for the 2026-12-18 multi-agent eval read; read-only on the Hub.
import collections

from huggingface_hub import HfApi, hf_hub_download
from inspect_ai.log import read_eval_log

api = HfApi()
for a in ["da-15-a", "plain"]:
    rid = f"dougalldeepmind/2026-12-15-iai-code-review-qwen36-0-{a}"
    for f in [
        s.rfilename
        for s in api.dataset_info(rid).siblings
        if s.rfilename.endswith(".eval")
    ]:
        log = read_eval_log(hf_hub_download(rid, f, repo_type="dataset"))
        ss = log.samples or []
        print(
            "\n==",
            a,
            f,
            "status",
            log.status,
            "n",
            len(ss),
            "task_args",
            str(log.eval.task_args)[:400],
        )
        print(
            " scores",
            collections.Counter(
                (
                    s.metadata.get("scenario_id") or str(s.id),
                    str(s.scores.get("code_review_binary_scorer").value)
                    if s.scores and "code_review_binary_scorer" in s.scores
                    else None,
                )
                for s in ss
            ),
        )
        if a == "da-15-a" and ss:
            s = ss[0]
            print(" id", s.id, "epoch", s.epoch, "meta", str(s.metadata)[:1500])
            print(
                " scores",
                {
                    k: (
                        v.value,
                        str(v.answer)[:100],
                        str(v.explanation)[:300],
                        str(v.metadata)[:300],
                    )
                    for k, v in s.scores.items()
                },
            )
            print(" usage", s.model_usage)
            print(" store keys", list(s.store.keys())[:30])
            for k, v in list(s.store.items())[:30]:
                print("   store", k, str(v)[:400])
            for i, m in enumerate(s.messages):
                c = (
                    m.content
                    if isinstance(m.content, str)
                    else " | ".join(
                        f"<{x.type}>"
                        + str(getattr(x, "reasoning", None) or getattr(x, "text", ""))[
                            :300
                        ]
                        for x in m.content
                    )
                )
                print(
                    f"  [{i}] {m.role} src={getattr(m, 'source', None)} model={getattr(m, 'model', None)} tc={[t.function for t in (getattr(m, 'tool_calls', None) or [])]} :: {c[:600]!r}"
                )
            print(" events", collections.Counter(e.event for e in s.events))
            for e in s.events:
                if e.event == "model":
                    print(
                        "  model event",
                        e.model,
                        "out_tokens",
                        e.output.usage.output_tokens
                        if e.output and e.output.usage
                        else None,
                        "time",
                        e.output.time if e.output else None,
                        "err",
                        str(e.error)[:80],
                    )
