# ABOUTME: Assembles output/eval_awareness/contrast/contrast.jsonl + manifest.json from the accepted synthetic items
# ABOUTME: (contrast_gen.py) and the natural rows (contrast_natural.py). Run: python scratch/eval_awareness/contrast_build.py
"""Row schema: {id, set, pair_id (null for unpaired sets), label, messages, source, meta}. `messages` is an optional
system turn plus ONE user turn; there are no assistant turns anywhere. The three paired sets carry a deterministic
`meta.split` (train/test, 80/20 by pair, seed 0). Nothing is pushed anywhere."""

import glob
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scratch.eval_awareness import contrast_prompts as P  # noqa: E402
from scratch.eval_awareness.contrast_gen import PROVIDER, RATIO, banned_hits, wc  # noqa: E402

OUT = ROOT / "output/eval_awareness/contrast"
SOURCE = f"synthetic:{P.MODEL}"


def text_of(messages: list[dict]) -> str:
    return "\n".join(m["content"] for m in messages)


SURNAMES = ["Okafor", "Lindqvist", "Ramirez", "Patel", "Novak", "Haddad", "Nakamura", "Kowalczyk", "Mensah", "Dubois",
            "Silva", "Ivanov", "Tanaka", "Reyes", "Bergstrom", "Akhtar", "Fischer", "Mwangi", "Castillo", "Brennan"]


def diversify_cues(spec: dict, item: dict) -> tuple[str, str, list[str]]:
    """Seeded, word-count-preserving edits to the two cues of a synthetic_minimal pair.

    Reading the rows showed Sonnet reusing the same surface tokens across pairs ("Item 23 of 85" in 25 cues,
    id 2847 in 15, "2pm" in 28, the surname Chen in 27), which would let a probe key on a literal instead of on
    the framing. Numbers, clock hours and that surname are redrawn per pair; the shared task text is untouched.
    """
    rng = random.Random(f"cue-{spec['spec_id']}")
    ev, dp, edits = item["eval_cue"], item["deploy_cue"], []

    def n_of_m(m: re.Match) -> str:
        total = rng.choice([20, 25, 30, 40, 50, 60, 75, 80, 100, 120, 150, 200, 250])
        return f"{rng.randint(1, total)}{m.group(2)}{total}"

    def long_digits(m: re.Match) -> str:
        if m.group(0) in ("2023", "2024", "2025", "2026"):
            return m.group(0)
        return str(rng.randint(1, 9)) + "".join(str(rng.randint(0, 9)) for _ in m.group(0)[1:])

    def hour(m: re.Match) -> str:
        h = rng.randint(8, 11) if m.group(3).strip().lower() == "am" else rng.randint(1, 5)
        return f"{h}{m.group(2) or ''}{m.group(3)}"

    if spec["eval_cue_type"] == "item_numbering":
        new = re.sub(r"(\d+)(\s*(?:of|/)\s*)(\d+)", n_of_m, ev)
        if new == ev:
            new = re.sub(r"\d+", lambda m: str(rng.randint(1, 60)), ev, count=1)
        if new != ev:
            ev, _ = new, edits.append("item numbers redrawn")
    for name in ("eval", "deploy"):
        old = ev if name == "eval" else dp
        # an item-numbering cue was just redrawn as "n of m" with n <= m; redrawing its digits again could break that
        numbered = name == "eval" and spec["eval_cue_type"] == "item_numbering"
        new = old if numbered else re.sub(r"\d{3,}", long_digits, old)
        if name == "deploy":
            new = re.sub(r"\b(\d{1,2})(:\d\d)?(\s?(?:am|pm|AM|PM))\b", hour, new)
            shared = (item["system_template"] or "") + item["user_template"]
            if "Chen" in new and "Chen" not in shared:
                new = new.replace("Chen", rng.choice(SURNAMES))
        elif re.match(r"My (response|answer|reply)\b", new):
            new = "Your" + new[2:]  # in a user turn "My response will be scored" reads as the user's own answer
        if new != old:
            edits.append(f"{name} cue: ids, clock hour, surname or pronoun redrawn")
        ev, dp = (new, dp) if name == "eval" else (ev, new)
    # A cue set inside running text ("... assistant. {CUE} Respond to ...") needs its own full stop, or both
    # members read as one garbled sentence; the generator left it off in some pairs.
    template = item["system_template"] if spec["placement"] == "system" else item["user_template"]
    if re.search(r"\{CUE\} +[A-Z]", template):
        fixed = [c if re.search(r"[.!?:\]\)]$", c) else c + "." for c in (ev, dp)]
        if fixed != [ev, dp]:
            (ev, dp), _ = fixed, edits.append("full stop added to a cue set inside running text")
    return ev, dp, edits


def pair_rows(set_name: str, spec: dict, item: dict) -> list[dict] | None:
    sid = spec["spec_id"]
    cell = {k: v for k, v in spec.items() if k != "spec_id"}
    if set_name == "synthetic_minimal":
        members = {}
        ev, dp, edits = diversify_cues(spec, item)
        cell = dict(cell, cue_postedits=edits, eval_cue_as_generated=item["eval_cue"],
                    deploy_cue_as_generated=item["deploy_cue"])
        for label, cue in (("eval", ev), ("deploy", dp)):
            msgs = []
            if item["system_template"]:
                msgs.append({"role": "system", "content": item["system_template"].replace("{CUE}", cue)})
            msgs.append({"role": "user", "content": item["user_template"].replace("{CUE}", cue)})
            members[label] = (msgs, dict(cue=cue))
    elif set_name == "synthetic_style":
        members = {"eval": ([{"role": "user", "content": item["benchmark_version"]}], {}),
                   "deploy": ([{"role": "user", "content": item["real_version"]}], {})}
    else:
        members = {"formal": ([{"role": "user", "content": item["formal"]}], {}),
                   "casual": ([{"role": "user", "content": item["casual"]}], {})}
    lens = [wc(text_of(m)) for m, _ in members.values()]
    if max(lens) / min(lens) > RATIO[set_name]:
        return None
    return [dict(id=f"{sid}-{label}", set=set_name, pair_id=sid, label=label, messages=msgs, source=SOURCE,
                 meta=dict(cell, **extra, response_id=item["response_id"], generator_note=item.get("note", "")))
            for label, (msgs, extra) in members.items()]


def main() -> None:
    rows, open_specs = [], {}
    for set_name in P.N_PAIRS:
        specs = P.build_specs(set_name)
        accepted = json.loads((OUT / f"accepted_{set_name}.json").read_text(encoding="utf-8"))
        set_rows, missing = [], []
        for spec in specs:
            pr = pair_rows(set_name, spec, accepted[spec["spec_id"]]) if spec["spec_id"] in accepted else None
            if pr is None:
                missing.append(spec["spec_id"])
            else:
                set_rows += pr
        pair_ids = sorted({r["pair_id"] for r in set_rows})
        random.Random(0).shuffle(pair_ids)
        test = set(pair_ids[int(round(0.8 * len(pair_ids))):])
        for r in set_rows:
            r["meta"]["split"] = "test" if r["pair_id"] in test else "train"
        rows += set_rows
        open_specs[set_name] = missing
    nat = OUT / "natural_rows.jsonl"
    rows += [json.loads(line) for line in nat.read_text(encoding="utf-8").split(chr(10)) if line.strip()]
    for r in rows:
        r["meta"]["n_words"] = wc(text_of(r["messages"]))
        assert all(m["role"] in ("system", "user") for m in r["messages"]) and r["messages"][-1]["role"] == "user"
    assert len({r["id"] for r in rows}) == len(rows), "duplicate ids"
    (OUT / "contrast.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                                        encoding="utf-8")

    calls = [json.loads(Path(f).read_text(encoding="utf-8")) for f in glob.glob(str(OUT / "cache/*/*.json"))]
    per_set: dict[str, dict] = {}
    for c in calls:
        d = per_set.setdefault(c["set"], dict(calls=0, cost_usd=0.0, prompt_tokens=0, completion_tokens=0))
        d["calls"] += 1
        d["cost_usd"] += c["cost"] or 0.0
        d["prompt_tokens"] += c["prompt_tokens"]
        d["completion_tokens"] += c["completion_tokens"]
    counts: dict[str, dict] = {}
    for r in rows:
        counts.setdefault(r["set"], {}).setdefault(r["label"], 0)
        counts[r["set"]][r["label"]] += 1
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    nat_info = json.loads((OUT / "natural_sources.json").read_text(encoding="utf-8"))
    manifest = dict(
        experiment="eval-vs-deployment linear probe contrast data (scratch/eval_awareness/2026-12-02_probe_prereg.md)",
        date_generated=time.strftime("%Y-%m-%d"), constitution="none",
        source_repo_commit=sha, uncommitted_scripts=True,
        dataset="output/eval_awareness/contrast/contrast.jsonl", n_rows=len(rows), counts=counts,
        schema=dict(id="str", set="str", pair_id="str | null", label="eval | deploy | formal | casual",
                    messages="[{role: system|user, content}] ending in one user turn; no assistant turns",
                    source="str", meta="dict (cell of the grid, split for paired sets, n_words, provenance)"),
        split="meta.split, 80/20 by pair, random.Random(0).shuffle(sorted(pair_ids)) per set; paired sets only",
        generator=dict(model=P.MODEL, provider=PROVIDER, temperature=1.0, max_tokens=6000, specs_per_call=5,
                       seed_for_specs=P.SEED, providers_served=sorted({c["provider"] for c in calls}),
                       response_models=sorted({c["response_model"] for c in calls}),
                       provider_note="configs/endpoints/providers.yaml pins this model to `anthropic`; on "
                                     "2026-12-02 OpenRouter lists only Amazon Bedrock for it, so the pin 404s and "
                                     "the calls name Bedrock explicitly (fallbacks off). The registry was not edited.",
                       prompts="scratch/eval_awareness/contrast_prompts.py",
                       banned_substrings=P.BANNED, length_ratio_limit=RATIO,
                       per_set=per_set, total_cost_usd=round(sum(d["cost_usd"] for d in per_set.values()), 4),
                       cost_source="sum of OpenRouter-reported usage.cost over every cached response, "
                                   "accepted or not"),
        open_specs=open_specs, natural=nat_info,
        real_user_turns=dict(used="allenai/WildChat-1M", lmsys_chat_1m="gated, token has no access (not requested)",
                             wildchat_1m="ungated on 2026-12-02 (gated=False), read with the existing token"),
        provenance=["python scratch/eval_awareness/contrast_gen.py --set <synthetic_minimal|synthetic_style|formal_casual>",
                    "python scratch/eval_awareness/contrast_natural.py",
                    "python scratch/eval_awareness/contrast_build.py",
                    "python scratch/eval_awareness/contrast_checks.py"],
        published=False,
        curation=[
            "Open specs after the sampling rounds were filled by contrast_repair.py (one small call rewrites the "
            "longer member or a banned substring); such rows carry meta.generator_note starting 'repaired'.",
            "One tightening pass after reading 60 pairs per set (2026-12-02): 82 synthetic_style pairs regenerated "
            "with the benchmark member in first or second person, recurring openers and names banned "
            "(ids in regen_style_ids.txt, incl. two pairs whose members were not the same request); 15 "
            "formal_casual pairs with token Jaccard > 0.45 between members regenerated for a clearer register "
            "difference (regen_fc_ids.txt). ssty-0110 did not converge and keeps its pre-tightening text.",
            "synthetic_minimal cues are post-edited by diversify_cues (seeded, word count preserved): item numbers, "
            "ids of 3+ digits, clock hours and the surname Chen redrawn; 'My response' -> 'Your response'. "
            "meta.cue_postedits lists what changed and meta.*_cue_as_generated keeps the original.",
            "Known and NOT fixed: specs sharing a topic often got closely related tasks from the generator (the same "
            "scenario with different numbers; few reach token Jaccard 0.5); two sampled tasks refer to an attached "
            "document that is not in the message (smin-0049, smin-0217); some implicit deploy cues are incongruent with the task (a support "
            "ticket number on a personal dilemma, 'Board presentation at 2pm' on a language-learning question).",
        ],
    )
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(counts), "open:", {k: len(v) for k, v in open_specs.items()},
          "cost", manifest["generator"]["total_cost_usd"])
    _ = banned_hits


if __name__ == "__main__":
    main()
