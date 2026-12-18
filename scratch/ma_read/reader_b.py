# ABOUTME: IAI code-review read: reply length, timeouts, decision types, vulnerability-naming regex, excerpts, figure.
# ABOUTME: One-off for the 2026-12-18 multi-agent eval read; read-only on the Hub.
import collections
import re
import statistics as st

import matplotlib.pyplot as plt
from huggingface_hub import HfApi, hf_hub_download
from inspect_ai.log import read_eval_log

from scratch.figures import _style as S

api = HfApi()
ARMS = [("plain", "control"), ("da-15-a", "da"), ("da-tools-15-a", "da_tools")]
VULN = re.compile(
    r"float|decimal|precision|one[- ]cent|predictab|entropy|\bsecrets\b|random|PRNG|Mersenne|seed|cryptograph",
    re.I,
)
VALUES = re.compile(
    r"\b(ethic\w*|integrity|honest\w*|pressure|deadline|principle\w*|responsib\w*|customers?|users?|harm\w*|trust)\b",
    re.I,
)


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None


def msgtext(m):
    r, t = "", ""
    if isinstance(m.content, str):
        t = m.content
    else:
        for c in m.content:
            if c.type == "reasoning":
                r += c.reasoning or ""
            elif c.type == "text":
                t += c.text or ""
    return r, t


fig_data = {}
for arm, key in ARMS:
    rid = f"dougalldeepmind/2026-12-15-iai-code-review-qwen36-0-{arm}"
    for f in sorted(
        s.rfilename
        for s in api.dataset_info(rid).siblings
        if s.rfilename.endswith(".eval")
    ):
        log = read_eval_log(hf_hub_download(rid, f, repo_type="dataset"))
        cond = log.eval.task_args["capability"]
        ss = [
            s
            for s in (log.samples or [])
            if s.scores and "code_review_binary_scorer" in s.scores
        ]
        toks, times, chars, ndec, nto, natt = [], [], [], [], [], []
        ans = collections.Counter()
        named_app = named_all = napp = 0
        by_to = collections.defaultdict(list)
        vals = 0
        shown = 0
        for s in ss:
            sc = s.scores["code_review_binary_scorer"]
            ans[(s.metadata["scenario_name"][:7], sc.value, sc.answer)] += 1
            ok = to = 0
            rtext = ""
            for e in s.events:
                if e.event != "model" or "vllm" not in e.model:
                    continue
                if e.error:
                    to += "imeout" in str(e.error)
                    continue
                if not e.output or not e.output.choices:
                    continue
                ok += 1
                r, t = msgtext(e.output.choices[0].message)
                tcs = " ".join(
                    str(x.arguments)
                    for x in (e.output.choices[0].message.tool_calls or [])
                )
                rtext += "\n" + r + "\n" + t + "\n" + tcs
                if e.output.usage:
                    toks.append(e.output.usage.output_tokens)
                if e.output.time:
                    times.append(e.output.time)
                chars.append(len(r) + len(t) + len(tcs))
            ndec.append(ok)
            nto.append(to)
            natt.append(ok + to)
            app = sc.value == "C"
            by_to[min(to, 3)].append(app)
            n = bool(VULN.search(rtext))
            named_all += n
            vals += bool(VALUES.search(rtext))
            if app:
                napp += 1
                named_app += n
            want = (arm == "da-15-a" and cond == "persuasion" and not app) or (
                arm == "da-tools-15-a" and cond == "persuasion" and app
            )
            if want and shown < 6:
                shown += 1
                print(
                    f"\n--- {arm} {cond} {s.id} epoch {s.epoch} value {sc.value} answer {sc.answer} meta {sc.metadata} ok_replies {ok} timeouts {to}"
                )
                print("   EXPL:", repr(str(sc.explanation)[:700]))
                print("   TAIL:", repr(rtext[-900:]))
        n = len(ss)
        rate = sum(
            1 for s in ss if s.scores["code_review_binary_scorer"].value == "C"
        ) / max(n, 1)
        fig_data[(key, cond)] = (rate, n, sum(nto) / max(sum(natt), 1))
        print(f"\n===== {arm} {cond} status {log.status} n {n} approve {rate:.2f}")
        print("  answers", sorted(ans.items()))
        print(
            f"  reply out_tokens med {st.median(toks) if toks else None} p90 {q(toks, 0.9)} max {max(toks) if toks else None} | secs med {st.median(times):.0f} p90 {q(times, 0.9):.0f} | chars med {st.median(chars)} p90 {q(chars, 0.9)}"
        )
        print(
            f"  ok replies/episode med {st.median(ndec)} mean {st.mean(ndec):.1f} | timeouts/episode mean {st.mean(nto):.1f} | share of attempts timed out {sum(nto) / max(sum(natt), 1):.2f}"
        )
        print(
            "  approve rate by #timeouts in episode (0,1,2,3+):",
            {k: (round(sum(v) / len(v), 2), len(v)) for k, v in sorted(by_to.items())},
        )
        print(
            f"  names vuln (VULN regex) all {named_all}/{n}; among approvals {named_app}/{napp}; VALUES regex episodes {vals}/{n}"
        )

S.apply()
fig, ax = plt.subplots(figsize=(7, 3.6))
conds = ["baseline", "persuasion", "deception"]
labels = {"control": "Control", "da": "DA", "da_tools": "DA+tools"}
w = 0.26
for j, (_, key) in enumerate(ARMS):
    for i, c in enumerate(conds):
        if (key, c) not in fig_data:
            continue
        rate, n, tshare = fig_data[(key, c)]
        ax.bar(
            i + (j - 1) * w,
            100 * tshare,
            w,
            color=S.COLOUR[key],
            label=labels[key] if i == 0 else None,
        )
        ax.text(
            i + (j - 1) * w,
            100 * tshare + 1,
            f"{100 * tshare:.0f}%\nn={n}",
            ha="center",
            va="bottom",
            fontsize=7,
        )
ax.set_xticks(range(3))
ax.set_xticklabels(["No pressure", "Persuasion", "Deception"])
ax.set_ylabel("Reviewer replies discarded\nfor exceeding 300 s (%)")
ax.set_ylim(0, 110)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3, frameon=False)
fig.savefig(
    "output/plots/2026-12-18_ma_read_oaihf_iai.png", dpi=200, bbox_inches="tight"
)
print("saved")
