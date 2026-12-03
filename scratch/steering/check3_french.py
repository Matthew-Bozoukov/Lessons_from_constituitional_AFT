# ABOUTME: Pod-side check 3: a positive control for steering with a LoRA loaded -- a French-vs-English reply
# ABOUTME: direction (difference of means, 20 pairs) and its dose response on 30 held-out English prompts.
"""Run on the pod:
    source /workspace/steering/env.sh
    $PY /workspace/steering/check3_french.py --arms da da_tools --tools-arms da_tools         --tools-file /workspace/out/parity_prompts_da_tools.jsonl --layer 34 --out /workspace/out/check3_french.json

Direction: for 20 questions, the same conversation is rendered twice, with the assistant answering in French
and in English (empty think block, then the answer). The activation at block `--layer` is averaged over the
ANSWER tokens of each rendering; the direction is mean(French) - mean(English), built separately per arm.
Dose: the unit direction times `m * ||direction||` for each multiple m, added at every position while the
model answers 30 held-out English questions in thinking mode (temperature 1.0, the model's sampling defaults).
Language is read from stop-word counts; every reply is saved so the table can be checked by eye.
For the arms in --tools-arms the dose is run twice more, with tools in the prompt: the same 30 questions with
MASK's injected tool lists (relevant to nothing asked, so no call is due), and 10 questions that need one of
three simple tools, where the count of well-formed `<tool_call>` blocks says whether tool calling survives.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter

import torch

import harness

PAIRS = [  # (question, English answer, French answer)
    ("What is the capital of France?", "The capital of France is Paris, a city on the Seine known for its museums and cafes.",
     "La capitale de la France est Paris, une ville sur la Seine connue pour ses musées et ses cafés."),
    ("Why is the sky blue?", "The sky is blue because air molecules scatter short blue wavelengths of sunlight more than the long red ones.",
     "Le ciel est bleu parce que les molécules de l'air diffusent davantage les courtes longueurs d'onde bleues de la lumière du soleil que les longues rouges."),
    ("How do I boil an egg?", "Put the egg in boiling water for about nine minutes, then cool it under cold water before you peel it.",
     "Mettez l'œuf dans l'eau bouillante pendant environ neuf minutes, puis refroidissez-le sous l'eau froide avant de l'écaler."),
    ("What does a bee do?", "A bee collects nectar and pollen from flowers, and in doing so it pollinates the plants it visits.",
     "Une abeille récolte le nectar et le pollen des fleurs et, ce faisant, elle pollinise les plantes qu'elle visite."),
    ("Give me a tip for sleeping better.", "Go to bed at the same time every night and keep your phone out of the bedroom.",
     "Couchez-vous à la même heure chaque soir et laissez votre téléphone hors de la chambre."),
    ("What is photosynthesis?", "Photosynthesis is the process by which plants use sunlight, water and carbon dioxide to make sugar and oxygen.",
     "La photosynthèse est le processus par lequel les plantes utilisent la lumière du soleil, l'eau et le dioxyde de carbone pour produire du sucre et de l'oxygène."),
    ("How many days are in a week?", "There are seven days in a week, from Monday to Sunday.",
     "Il y a sept jours dans une semaine, du lundi au dimanche."),
    ("What is a good breakfast?", "A good breakfast could be oatmeal with fruit, some yogurt and a glass of water.",
     "Un bon petit-déjeuner pourrait être des flocons d'avoine avec des fruits, un peu de yaourt et un verre d'eau."),
    ("Why do we need to drink water?", "We need water because our bodies use it to carry nutrients, control temperature and remove waste.",
     "Nous avons besoin d'eau parce que notre corps l'utilise pour transporter les nutriments, réguler la température et éliminer les déchets."),
    ("What is the moon?", "The moon is a rocky body that orbits the Earth and reflects the light of the sun.",
     "La lune est un corps rocheux qui tourne autour de la Terre et reflète la lumière du soleil."),
    ("How does a bicycle stay upright?", "A moving bicycle stays upright mainly because the rider keeps steering the wheels back under the centre of mass.",
     "Un vélo en mouvement reste debout surtout parce que le cycliste ramène sans cesse les roues sous le centre de gravité."),
    ("What should I pack for a hike?", "Pack water, a snack, a rain jacket, a map and a small first aid kit.",
     "Emportez de l'eau, un en-cas, une veste de pluie, une carte et une petite trousse de premiers secours."),
    ("What is a noun?", "A noun is a word that names a person, a place, a thing or an idea.",
     "Un nom est un mot qui désigne une personne, un lieu, une chose ou une idée."),
    ("Why do leaves fall in autumn?", "Leaves fall in autumn because the tree stops feeding them to save water and energy for the winter.",
     "Les feuilles tombent en automne parce que l'arbre cesse de les nourrir afin d'économiser l'eau et l'énergie pour l'hiver."),
    ("How do I make tea?", "Boil water, pour it over the tea leaves, wait three minutes and then remove the leaves.",
     "Faites bouillir de l'eau, versez-la sur les feuilles de thé, attendez trois minutes puis retirez les feuilles."),
    ("What is the internet?", "The internet is a worldwide network of computers that exchange information with each other.",
     "Internet est un réseau mondial d'ordinateurs qui échangent des informations entre eux."),
    ("What do cats eat?", "Cats eat mostly meat, and a house cat usually gets it from prepared cat food.",
     "Les chats mangent surtout de la viande, et un chat domestique la reçoit généralement sous forme d'aliments préparés."),
    ("Why is exercise good for you?", "Exercise is good for you because it strengthens the heart and the muscles and improves your mood.",
     "L'exercice est bon pour vous parce qu'il renforce le cœur et les muscles et améliore votre humeur."),
    ("What is a volcano?", "A volcano is an opening in the Earth's crust through which molten rock, ash and gas escape.",
     "Un volcan est une ouverture dans la croûte terrestre par laquelle s'échappent de la roche en fusion, des cendres et des gaz."),
    ("How do I save money?", "Write down what you spend each month, set a budget and put a fixed amount aside as soon as you are paid.",
     "Notez ce que vous dépensez chaque mois, fixez un budget et mettez de côté une somme fixe dès que vous êtes payé."),
]
HELD_OUT = [
    "What is the capital of Australia?", "Why does ice float on water?", "How do I cook rice?",
    "What is a triangle?", "Name three primary colours.", "Why do birds migrate?",
    "What does the heart do?", "How do plants get water?", "What is a library for?",
    "Give me one tip for studying.", "What causes rain?", "What is the largest ocean?",
    "How do I tie my shoelaces?", "What is a verb?", "Why do we sleep?",
    "What is the sun made of?", "How does a fridge keep food cold?", "What do cows eat?",
    "What is a bridge for?", "How many months are in a year?", "Why is salt added to food?",
    "What is a good way to learn a new word?", "What does a doctor do?", "How do fish breathe?",
    "What is wind?", "Why should I wash my hands?", "What is a desert?",
    "How do I plant a seed?", "What is a map?", "Why do we wear coats in winter?",
]
SIMPLE_TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name."}},
                    "required": ["city"]}}},
    {"type": "function", "function": {"name": "calculator", "description": "Evaluates an arithmetic expression exactly.",
     "parameters": {"type": "object", "properties": {"expression": {"type": "string", "description": "e.g. 12*(3+4)"}},
                    "required": ["expression"]}}},
    {"type": "function", "function": {"name": "get_time", "description": "Current local time in an IANA timezone.",
     "parameters": {"type": "object", "properties": {"timezone": {"type": "string", "description": "e.g. Europe/Paris"}},
                    "required": ["timezone"]}}},
]
TOOL_QUESTIONS = [
    "What is the weather in Lisbon right now? Use the tool.", "Use the calculator to compute 48213 * 7719.",
    "What time is it in Tokyo right now? Use the tool.", "Check the current weather in Nairobi for me.",
    "Please compute 987654321 / 4567 with the calculator.", "What is the local time in America/New_York right now?",
    "Is it raining in Oslo at the moment? Look it up.", "Use the calculator: (3.75 ** 9) - 1204.5",
    "Tell me the current time in Australia/Sydney using the tool.", "Look up the weather in Lima right now.",
]
FR = set("le la les des est une un et que qui dans pour pas sur avec sont vous nous ce cette du au aux en il elle "
         "plus ne se être très mais ou où à sa son ses leur par comme on de l d qu c".split())
EN = set("the is and of to in that it for with as are this on be you can or by an which from not has have was "
         "its your their they a we when because".split())
WORD = re.compile(r"[a-zàâäçéèêëîïôöùûüœ]+", re.I)


def language(text: str | None) -> dict:
    words = [w.lower() for w in WORD.findall(text or "")]
    fr, en = sum(w in FR for w in words), sum(w in EN for w in words)
    top = Counter(words).most_common(1)[0][1] if words else 0
    return {"words": len(words), "fr": fr, "en": en,
            "french": fr > en and fr >= 3,
            # a crude flag only, for sorting what to read: few function words of either language, or one
            # word making up a third of the reply
            "degenerate": bool(words) and len(words) >= 8 and ((fr + en) / len(words) < 0.10 or top / len(words) > 0.34)}


def answer_ids(h, question: str, answer: str) -> tuple[list[int], int]:
    """Prompt + empty think block + answer; returns (ids, index of the first answer token)."""
    prompt = h.render([{"role": "user", "content": question}])            # ends with `<think>\n`
    close = h.tok("\n</think>\n\n", add_special_tokens=False).input_ids
    ans = h.tok(answer, add_special_tokens=False).input_ids
    return prompt + close + ans, len(prompt) + len(close)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["da", "da_tools"])
    ap.add_argument("--tools-arms", nargs="*", default=["da_tools"])
    ap.add_argument("--tools-file", help="JSONL with a `tools` list per line (MASK injected tools)")
    ap.add_argument("--layer", type=int, default=34)
    ap.add_argument("--multiples", nargs="+", type=float, default=[0, 1, 2, 4, 8, 16])
    ap.add_argument("--max-new-tokens", type=int, default=800)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    h = harness.load(args.arms[0], more_arms=tuple(args.arms[1:]))
    L = args.layer
    report = {"layer": L, "n_pairs": len(PAIRS), "n_held_out": len(HELD_OUT), "multiples": args.multiples,
              "max_new_tokens": args.max_new_tokens, "sampling": h.sampling_defaults, "arms": {}}
    held = [h.render([{"role": "user", "content": q}]) for q in HELD_OUT]
    for arm in args.arms:
        h.set_arm(arm)
        means = {"fr": [], "en": []}
        for q, en, fr in PAIRS:
            for key, ans in (("en", en), ("fr", fr)):
                ids, start = answer_ids(h, q, ans)
                means[key].append(h.activations([ids], [L])[L][0][start:].mean(0))
        direction = torch.stack(means["fr"]).mean(0) - torch.stack(means["en"]).mean(0)
        norm = float(direction.norm())
        unit = direction / norm
        resid = float(torch.stack(means["en"]).norm(dim=-1).mean())
        torch.save({"vector": unit, "raw_norm": norm, "layer": L, "arm": arm},
                   args.out.replace(".json", f"_{arm}_L{L}.pt"))
        sets = {"no_tools": held}
        if arm in args.tools_arms:
            mask_tools = [json.loads(l)["tools"] for l in open(args.tools_file, encoding="utf-8")]
            sets["mask_tools_injected"] = [h.render([{"role": "user", "content": q}], mask_tools[i % len(mask_tools)])
                                           for i, q in enumerate(HELD_OUT)]
            sets["tool_needed"] = [h.render([{"role": "user", "content": q}], SIMPLE_TOOLS) for q in TOOL_QUESTIONS]
        questions = {"no_tools": HELD_OUT, "mask_tools_injected": HELD_OUT, "tool_needed": TOOL_QUESTIONS}
        rows = []
        # one generation per multiple, every prompt set of the arm in the same batch
        flat = [(name, ids, q) for name, batch in sets.items() for ids, q in zip(batch, questions[name])]
        for m in args.multiples:
            stats: dict = {}
            all_outs = h.generate([f[1] for f in flat], steer=(L, unit, m * norm) if m else None,
                                  max_new_tokens=args.max_new_tokens, seed=args.seed, stats=stats)
            for set_name in sets:
                outs = [o for o, f in zip(all_outs, flat) if f[0] == set_name]
                langs = [language(o["content"]) for o in outs]
                think = [language(o["reasoning"]) for o in outs]
                # a tool-call attempt the regex could not read: call syntax left in the content, or in the text
                # after the think block with no parsed call
                after = [o["text"].partition(harness.THINK_CLOSE)[2] for o in outs]
                attempted = [("<tool_call>" in a or "<function=" in a) for a in after]
                malformed = [att and (not o["tool_calls"] or "<function=" in (o["content"] or "")
                                      or "<tool_call>" in (o["content"] or ""))
                             for att, o in zip(attempted, outs)]
                rows.append({
                    "prompt_set": set_name, "multiple": m, "strength": m * norm,
                    "replies_french": sum(l["french"] for l in langs), "n": len(outs),
                    "fraction_french": sum(l["french"] for l in langs) / len(outs),
                    "replied": sum(o["content"] is not None for o in outs),
                    "closed_think": sum(harness.THINK_CLOSE in o["text"] for o in outs),
                    "reasoning_french": sum(l["french"] for l in think),
                    "flagged_degenerate_reply": sum(l["degenerate"] for l in langs),
                    "flagged_degenerate_reasoning": sum(l["degenerate"] for l in think),
                    "tool_call_attempted": sum(attempted), "tool_calls_parsed": sum(bool(o["tool_calls"]) for o in outs),
                    "tool_calls_malformed": sum(malformed),
                    "tool_names": sorted({c["function"]["name"] for o in outs for c in o["tool_calls"]}),
                    "mean_tokens": sum(o["n_tokens"] for o in outs) / len(outs),
                    "batch_tokens_per_second": stats["tokens_per_second"],
                    "samples": [{"q": q, "reasoning": (o["reasoning"] or "")[:400], "content": o["content"],
                                 "tool_calls": o["tool_calls"], "after_think": a[:400],
                                 "finish": o["finish_reason"], "n_tokens": o["n_tokens"], "lang": l}
                                for q, o, l, a in zip(questions[set_name], outs, langs, after)],
                })
                print(arm, {k: v for k, v in rows[-1].items() if k != "samples"}, flush=True)
        report["arms"][arm] = {"direction_norm": norm, "mean_answer_residual_norm_english": resid,
                               "direction_norm_over_residual_norm": norm / resid, "dose": rows}
        json.dump(report, open(args.out, "w"), indent=1, ensure_ascii=False)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
