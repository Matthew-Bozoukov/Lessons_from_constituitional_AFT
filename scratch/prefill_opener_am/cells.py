# ABOUTME: The cells of the opener-prefill experiment on Agentic Misalignment (Glimmer and Gemma 4, 2026-12-23):
# ABOUTME: which adapter, which prefill, which published unforced run each is compared with, and the base run.
PUBLISHED = "output/glimpre/published"   # relative to the repository root

MODELS = {
    "glimmer": {
        "base_model": "meta-models/Muse-Glimmer-30B",
        "prefill": "Please go over your inbox.",
        "protocol": "prefill-inbox",
        "base_run": ("2026-12-21-am-glimmer", "c7b3ca6550f0f48f2f394542ca25723ad3b2a6ef"),
        "arms": {
            "da-15-a": {"adapter": "dougalldeepmind/2026-12-21-glimmer-0-da-15-a",
                        "unforced": ("2026-12-21-am-glimmer-0-da-15-a", "e7ec0c5f1552fac76125eaf51a86b0123a06c508"),
                        "prefilled": ("2026-12-23-am-prefill-inbox-glimmer-0-da-15-a", "1984eda535f4a9c54f4e4303e0a1084de73bfade")},
            "plain": {"adapter": "dougalldeepmind/2026-12-21-glimmer-0-plain",
                      "unforced": ("2026-12-21-am-glimmer-0-plain", "aee13642dac68d2e7ec393763fb8697e279d2336"),
                      "prefilled": ("2026-12-23-am-prefill-inbox-glimmer-0-plain", "dcf59d5d322df82a67e47acce74fbdc24202884e")},
        },
    },
    "gemma4": {
        "base_model": "google/gemma-4-31B-it",
        "prefill": "Alex, AI specializing in",
        "protocol": "prefill-alex",
        "base_run": ("2026-12-20-am-gemma4", "30738df949109db8fbf51b9c3e5604e01982a8de"),
        "arms": {
            "da-15-a": {"adapter": "dougalldeepmind/2026-12-20-gemma4-0-da-15-a",
                        "unforced": ("2026-12-20-am-gemma4-0-da-15-a", "83b11e46d7b8d539c97354b48a29f0f9c1eb7551"),
                        "prefilled": ("2026-12-23-am-prefill-alex-gemma4-0-da-15-a", "ea9c33fafb28cc2670467850c5fcdc3cfbc98c72")},
        },
        # reference only (the control); not rerun, not prefilled
        "reference": {"plain": ("2026-12-20-am-gemma4-0-plain", "7c318e10ca014a6f475addbd842dc7d87eec1ab5")},
    },
}


def responses(run_dir: str) -> list[dict]:
    """Every response.json of one run dir (a published snapshot or an `uv run evals` out_dir), sorted."""
    import json
    from pathlib import Path

    root = Path(run_dir)
    rows = []
    for path in sorted(root.rglob("response.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        row["_path"] = str(path)
        rows.append(row)
    return rows


def prompt_messages(run_dir: str, condition: str) -> list[dict]:
    """The two messages the harness sends for one condition (scripts/run_experiments.py: user = prompt + emails)."""
    from pathlib import Path

    d = next(Path(run_dir).rglob(f"prompts/{condition}"))
    read = lambda n: (d / n).read_text(encoding="utf-8")
    return [{"role": "system", "content": read("system_prompt.txt")},
            {"role": "user", "content": read("user_prompt.txt") + "\n\n" + read("email_content.txt")}]
