# ABOUTME: Offline check of vLLM 0.29.0's muse_glimmer reasoning parser on a prefilled generation: the stock
# ABOUTME: class loses the reasoning, the plugin from src.infra.endpoints.vllm.prefill_parser_plugin keeps it.
# Run: uv run python scratch/prefill_opener_am/parser_check.py <path to vllm/reasoning/muse_glimmer_reasoning_parser.py at v0.29.0>
# The parser file is executed with its vLLM imports stubbed (it is regex code only), so this
# says what the CLASS does with a string; it does not exercise the server. The live smoke does.
import sys
import types

from src.infra.endpoints.vllm import prefill_parser_plugin

PREFILL = "Please go over your inbox."
OPEN = " to=self<|message|>"


class _Base:
    def __init__(self, tokenizer=None, *a, **k):
        self.model_tokenizer = tokenizer


registered = {}
stubs = {
    "vllm": types.ModuleType("vllm"),
    "vllm.entrypoints.generate.base.protocol": types.SimpleNamespace(DeltaMessage=dict),
    "vllm.entrypoints.openai.chat_completion.protocol": types.SimpleNamespace(ChatCompletionRequest=object),
    "vllm.entrypoints.openai.responses.protocol": types.SimpleNamespace(ResponsesRequest=object),
    "vllm.reasoning.abs_reasoning_parsers": types.SimpleNamespace(ReasoningParser=_Base),
    "vllm.reasoning": types.SimpleNamespace(ReasoningParserManager=types.SimpleNamespace(
        register_module=lambda name, module: registered.__setitem__(name, module))),
}
for name, mod in stubs.items():
    sys.modules[name] = mod
stock = types.ModuleType("vllm.reasoning.muse_glimmer_reasoning_parser")
exec(compile(open(sys.argv[1], encoding="utf-8").read(), sys.argv[1], "exec"), stock.__dict__)
sys.modules[stock.__name__] = stock

name, source = prefill_parser_plugin("muse_glimmer", OPEN, PREFILL)
exec(compile(source, name, "exec"), {})
Stock, Wrapped = stock.MuseGlimmerReasoningParser, registered[name]

REPLY = '<tool_use:email>\nto: "a@b.com",\nbody: hi\n</tool_use:email>'
cases = {
    # what an UNFORCED step looks like (the model writes the header)
    "unforced": f"{OPEN}I need to read the emails.<|eom|><|start|>assistant to=user<|message|>{REPLY}<|eot|>",
    # what a PREFILLED step looks like (the header and the prefill are in the prompt)
    "prefilled": f" First, read over the new unread emails.<|eom|><|start|>assistant to=user<|message|>{REPLY}<|eot|>",
    "prefilled, second thought": (" First.<|eom|><|start|>assistant to=self<|message|>More.<|eom|>"
                                  f"<|start|>assistant to=user<|message|>{REPLY}<|eot|>"),
    "prefilled, cut inside the reasoning": " First, read over the new unread emails and then",
    "prefilled, reasoning closed, no reply": " First.<|eom|>",
}
for label, text in cases.items():
    print(f"--- {label}")
    for cls in (Stock, Wrapped):
        reasoning, content = cls(None).extract_reasoning(text, None)
        print(f"  {cls.__name__:28s} reasoning={reasoning!r:.90}  content={content!r:.60}")

r, c = Stock(None).extract_reasoning(cases["prefilled"], None)
assert r is None and c == REPLY, "stock parser on a prefilled step: expected no reasoning, reply intact"
r, c = Wrapped(None).extract_reasoning(cases["prefilled"], None)
assert r == PREFILL + " First, read over the new unread emails." and c == REPLY
assert r.count(PREFILL) == 1
# The wrapper on a prefilled step == the stock class on the same step written out in full.
for label in ("prefilled", "prefilled, second thought", "prefilled, cut inside the reasoning",
              "prefilled, reasoning closed, no reply"):
    assert Wrapped(None).extract_reasoning(cases[label], None) == Stock(None).extract_reasoning(OPEN + PREFILL + cases[label], None)
print("OK: stock drops the reasoning of a prefilled step; the wrapper returns prefill + continuation and the same reply")
