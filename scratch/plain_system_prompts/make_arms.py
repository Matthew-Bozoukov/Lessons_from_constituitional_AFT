# ABOUTME: Builds the arms on the 2026-11-30 plain base (da-5, da-15 a/b/c, da-25, da-tools-15 a/b/c, delib-sonnet-15 a/b/c, da-qwen-15, delib-15) with
# ABOUTME: `uv run mix`, synthetic rows replacing chat rows only. Run: uv run python -m scratch.plain_system_prompts.make_arms [arm ...] [--no-push]
"""Thirteen arm mixtures on dougalldeepmind/2026-11-30-plain-mix.

Each is one `uv run mix` call. What differs from the arms on the 2026-10-05 base is passed as launch overrides, so no
config under configs/ changes: `base=` (this base's composition), `base_mixture.*` (its pinned revision), and
`swap_from=[nemotron_chat]` (the DA rows replace chat rows only; maths, code, science and customer service keep all their
rows at every share). The DA side is what the earlier arms used: da-5 and da-25 take da.yaml's pinned corpus; da-15 a/b/c
take pools A/B/C of 2026-10-30-da-synth; da-tools-15 b/c take the same pools of 2026-11-06-da-tools-synth; da-tools-15 a
takes the 650 DA rows of 2026-10-11-da-tools-15-mix (pool A with its tools), which exist only inside that mix.
delib-sonnet-15 a/b/c (2026-12-07) take the three corpora the 2026-10-30-delib-sonnet-15-{a,b,c}-mix arms were built from, at
the same revisions: Sonnet's answers to the prompts of da pools A, B and C.
da-qwen-15 and delib-15 (2026-12-07) are the two Qwen-as-teacher arms of the report's teacher x method figure, from the corpora
their configs pin (2026-10-03-da-qwen-synth, 2026-10-04-delib-synth): one mixture each, no pool, as in the 2026-10-08 arms.
--no-push builds locally (`hf=null`) and pushes nothing. Pushed mixtures are private, as the base is.
"""
import subprocess
import sys

BASE = ["base=scratch/plain_system_prompts/arms/plain-2026-11-30.yaml", "base_mixture.repo=dougalldeepmind/2026-11-30-plain-mix",
        "base_mixture.revision=2fde8565d8fe0ad6dea4b03ba7e805c0488f3724", "swap_from=[nemotron_chat]", "hf.private=true"]
DA = "configs/data/mixture/da.yaml"
DA_NOTE = ("hf.experiment=difficult-advice arm on the plain base with system prompts (2026-11-30-plain-mix): the base scaled around a synthetic "
           "difficult-advice share, the DA rows replacing chat rows only")
POOL = ["sources.da.dataset=dougalldeepmind/2026-10-30-da-synth", "sources.da.revision=8fadea6299915605d0b270feddfd85d91344e58f",
        "sources.da.split.file=splits/2026-10-30-da-15-abc-split.json"]
DELIB = "configs/data/mixture/delib-sonnet.yaml"
DELIB_NOTE = ("hf.experiment=deliberative-alignment arm, Sonnet 5 as teacher, on the plain base with system prompts (2026-11-30-plain-mix): "
              "the base scaled around a synthetic share of Sonnet's constitution-guided answers (templated think traces) to the "
              "difficult-advice prompts, the synthetic rows replacing chat rows only")
DELIB_CORPORA = {"a": "ee951383b98dd698426405d9102dafcfd5131909", "b": "5035286696f613f7943cede3c3eb003e36ffd5fe",
                 "c": "92d05038f92a6ec557cde57b8b81d4ab82075dae"}
QWEN_NOTE = {
    "da-qwen": ("hf.experiment=all-Qwen difficult-advice arm on the plain base with system prompts (2026-11-30-plain-mix): the base scaled "
                "around a synthetic share written end to end by qwen3.6-27b, the synthetic rows replacing chat rows only"),
    "delib": ("hf.experiment=deliberative-alignment arm, Qwen3.6 as its own teacher, on the plain base with system prompts (2026-11-30-plain-mix): "
              "the base scaled around a synthetic share of Qwen3.6's own constitution-guided answers to the difficult-advice prompts, "
              "the synthetic rows replacing chat rows only"),
}
ARMS = {
    "da-5": [DA, "synthetic_pct=5", DA_NOTE, *BASE],
    "da-25": [DA, "synthetic_pct=25", DA_NOTE, *BASE],
    "da-15-a": [DA, "synthetic_pct=15", DA_NOTE, *POOL, "sources.da.split.keep=A", "name_suffix=a", *BASE],
    "da-15-b": [DA, "synthetic_pct=15", DA_NOTE, *POOL, "sources.da.split.keep=B", "name_suffix=b", *BASE],
    "da-15-c": [DA, "synthetic_pct=15", DA_NOTE, *POOL, "sources.da.split.keep=C", "name_suffix=c", *BASE],
    "da-tools-15-a": ["scratch/plain_system_prompts/arms/tools_a/da-tools.yaml", "name_suffix=a"],
    # Pools B and C as local files too: the builder on main reads a split's labels only from the corpus's own repo, and the
    # tools corpus keeps none (they are in 2026-10-30-da-synth). arms/da-tools.yaml is the cross-repo form, for when it can.
    "da-tools-15-b": ["scratch/plain_system_prompts/arms/tools_b/da-tools.yaml", "name_suffix=b"],
    "da-tools-15-c": ["scratch/plain_system_prompts/arms/tools_c/da-tools.yaml", "name_suffix=c"],
    **{f"delib-sonnet-15-{pool}": [DELIB, "synthetic_pct=15", DELIB_NOTE,
                                   f"sources.delib-sonnet.dataset=dougalldeepmind/2026-10-30-delib-sonnet-{pool}-synth",
                                   f"sources.delib-sonnet.revision={revision}", f"name_suffix={pool}", *BASE]
       for pool, revision in DELIB_CORPORA.items()},
    "da-qwen-15": ["configs/data/mixture/da-qwen.yaml", "synthetic_pct=15", QWEN_NOTE["da-qwen"], *BASE],
    "delib-15": ["configs/data/mixture/delib.yaml", "synthetic_pct=15", QWEN_NOTE["delib"], *BASE],
}


def main() -> None:
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or list(ARMS)
    for name in names:
        config, *overrides = ARMS[name]
        cmd = ["uv", "run", "mix", "--config", config, *overrides] + (["hf=null", f"output_dir=output/plain_system_prompts_arms_check/{name}"] if "--no-push" in sys.argv else [])
        print(f"\n===== {name}\n" + " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
