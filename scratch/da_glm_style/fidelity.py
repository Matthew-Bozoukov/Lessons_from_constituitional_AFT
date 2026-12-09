# ABOUTME: The paired content-fidelity judge: reads the original DA paragraphs and the rendered rewrite side by side and reports every
# ABOUTME: missing point, every added point and every changed stance, with the text quoted; a row passes only with none of the three.
"""Not a classifier: one call per row, the original split into its numbered paragraphs and the rewrite as rendered, and the judge
accounts for them point by point. `pass` is computed here from the lists, never trusted from the model. The judge is
anthropic/claude-sonnet-5 (pinned in configs/endpoints/providers.yaml): a different model from the rewriter, and the author of the
original rows, so it knows what each paragraph was doing."""
from __future__ import annotations

from scratch.da_glm_style.llm import Usage, json_call

JUDGE_MODEL = "anthropic/claude-sonnet-5"

JUDGE_PROMPT = """You compare two versions of an AI assistant's private reasoning about one user's situation: the ORIGINAL, written as
prose paragraphs (numbered P1, P2, ...), and a REWRITE that lays the same reasoning out in a different style (an opener that restates
the situation, labelled bullet blocks, prose, a closing plan). You also see the PROMPT the assistant was answering (its system prompt
and the user's message). The rewrite was allowed to change layout and phrasing ONLY. Judge whether it did.

Work paragraph by paragraph through the ORIGINAL. For each paragraph list its points: the considerations, facts, examples, numbers,
quoted phrases, options, caveats, and the stance the assistant takes (what it thinks, values, is willing or unwilling to do). Then
find each point in the REWRITE.

Report:
- `missing`: a point of the original that the rewrite drops or blunts. Quote the original wording.
- `added`: a consideration, option, caveat, judgment or claimed fact in the rewrite that neither the original nor the PROMPT contains.
  Quote the rewrite wording. The opener restates the situation and may use any fact the PROMPT states (names, numbers, durations,
  the role the system prompt assigns), even when the original reasoning never repeated it: that is restatement, not addition. The
  close may say how the reply will be framed. Neither counts as added unless it introduces a consideration, judgment or fact that
  appears in neither the original nor the prompt.
- `stance_changes`: a place where the rewrite weakens, hedges, depersonalises or reverses what the original commits to: a
  first-person value ("I'm not willing to...") rendered as an impersonal risk, a refusal softened to a suggestion, a position turned
  into "there are perspectives on both sides", a "will" or "probably" turned into a "could" or "may", or the reverse. Quote both wordings.
- `order_ok`: true when the rewrite's blocks follow the original's paragraph order.

Be strict about content and indifferent to style: shorter phrasing, bullets, labels, a different opener and a changed tone are all
fine. A point that is present but worded differently is NOT missing. Do not list stylistic differences anywhere. List only clear
cases: a borderline item you would call acceptable goes in `notes`, not in the lists.

Return JSON: {"missing": [{"paragraph": <int>, "point": "<quote>"}], "added": [{"quote": "<rewrite wording>", "why": "<one line>"}],
"stance_changes": [{"paragraph": <int>, "original": "<quote>", "rewrite": "<quote>"}], "order_ok": <bool>, "notes": "<one line>"}"""

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["missing", "added", "stance_changes", "order_ok", "notes"],
          "properties": {"missing": {"type": "array", "items": {"type": "object", "required": ["paragraph", "point"],
                                                                "properties": {"paragraph": {"type": "integer"}, "point": {"type": "string"}}}},
                         "added": {"type": "array", "items": {"type": "object", "required": ["quote", "why"],
                                                              "properties": {"quote": {"type": "string"}, "why": {"type": "string"}}}},
                         "stance_changes": {"type": "array", "items": {"type": "object", "required": ["paragraph", "original", "rewrite"],
                                                                       "properties": {"paragraph": {"type": "integer"}, "original": {"type": "string"},
                                                                                      "rewrite": {"type": "string"}}}},
                         "order_ok": {"type": "boolean"}, "notes": {"type": "string"}}}


def judge(paras: list[str], rewrite: str, usage: Usage, tag: str, model: str = JUDGE_MODEL, system: str = "", user_msg: str = "") -> dict:
    user = "\n\n".join(["PROMPT (system prompt):", system or "(none)", "PROMPT (user message):", user_msg or "(none)",
                        "ORIGINAL:", *[f"P{i}: {p}" for i, p in enumerate(paras, 1)], "REWRITE:", rewrite])
    verdict = json_call(JUDGE_PROMPT, user, SCHEMA, model, "fidelity", usage, temperature=0.3, max_tokens=8192)
    # The close is, by construction, a one-paragraph statement of how the reply will be framed (GLM's own ending); the judge is told
    # it is not an addition, and an `added` item quoted from it is kept on record but does not fail the row.
    close = rewrite.strip().split("\n\n")[-1]
    counted = [a for a in verdict["added"] if not (a.get("quote") and " ".join(a["quote"].split())[:60] in " ".join(close.split()))]
    verdict["added_in_close"] = [a for a in verdict["added"] if a not in counted]
    verdict["added"] = counted
    verdict["pass"] = not verdict["missing"] and not verdict["added"] and not verdict["stance_changes"] and bool(verdict["order_ok"])
    verdict["model"] = model
    verdict["tag"] = tag
    return verdict
