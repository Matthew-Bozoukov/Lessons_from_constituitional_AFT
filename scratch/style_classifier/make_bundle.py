# ABOUTME: Writes the lean copies of the style-classifier data that the fine-tune queue reads on the pod (ids, labels and text fields only), with the
# ABOUTME: occlusion variants of the test set added. Run: uv run python -m scratch.style_classifier.make_bundle [--data output/style_classifier/data]
import json
from pathlib import Path

import fire

from scratch.style_classifier import common as C

VARIANTS = {"text_noq": C.drop_placeholders, "text_flat": C.flatten_layout, "text_noopener": C.drop_opener}


def variants(text: str) -> dict:
    """The occlusion inputs for one test trace: placeholders removed, layout flattened, first line removed, and the content-masked form of the
    flattened text (what is left when both content words and layout are gone). `text_cm` (content words masked) is already stored."""
    v = {k: f(text) for k, f in VARIANTS.items()}
    v["text_cm_flat"] = C.content_mask(v["text_flat"])
    v["text_cm_noq"] = C.content_mask(v["text_noq"])
    return v


def main(data: str = "output/style_classifier/data", only: str = "") -> None:
    src, out = Path(data), Path(data).parent / (Path(data).name.replace("data", "bundle"))
    out.mkdir(parents=True, exist_ok=True)
    keep = {"train": ["id", "cls", "label", "text", "text_cm", "context"], "dev": ["id", "cls", "label", "text", "text_cm", "context"],
            "test": ["id", "cls", "label", "text", "text_cm", "context"], "base_all": ["id", "cls", "label", "text", "text_cm"],
            "rewrites": ["id", "text", "text_cm"], "apply": ["id", "text", "text_cm"]}
    for name, fields in keep.items():
        if only and name not in (only.split(",") if isinstance(only, str) else only):
            continue
        n = 0
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for line in open(src / f"{name}.jsonl", encoding="utf-8"):
                r = json.loads(line)
                row = {k: r[k] for k in fields}
                if name == "test":
                    row.update(variants(r["text"]))
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
        print(f"{name}: {n} rows, {(out / f'{name}.jsonl').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    fire.Fire(main)
