"""Pick the fixed IAM handwriting subset for issue #128 and write its lines as RGB PNG files.

The subset is a seeded sample of the test split of Teklia/IAM-line (the IAM Handwriting Database as line images:
grayscale JPEG, 128 px high), at a pinned dataset revision. Each line is written as an RGB PNG, so the Java and
Python sides decode exactly the same pixels, with `lines.json` (index, transcription, size) next to them.

IAM is published for non-commercial research: write the lines to a scratch folder, not into the repository.

Usage: python iam128/make_subset.py --out DIR [--n 500]
"""
import argparse
import json
import random
from pathlib import Path

DATASET = "Teklia/IAM-line"
REVISION = "fbdad97500ce54635c0d1ba306bf535cb40656cf"
SPLIT = "test"
SEED = 128


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=500)
    a = p.parse_args()
    from datasets import load_dataset

    out = Path(a.out)
    (out / "lines").mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(DATASET, split=SPLIT, revision=REVISION)
    lines = []
    for index in sorted(random.Random(SEED).sample(range(len(dataset)), a.n)):
        example = dataset[index]
        image = example["image"].convert("RGB")
        image.save(out / "lines" / f"{index:04d}.png")
        lines.append({"index": index, "text": example["text"], "width": image.width, "height": image.height})
    (out / "lines.json").write_text(json.dumps(lines, ensure_ascii=False, indent=1))
    widths = [line["width"] for line in lines]
    print(f"{len(lines)} of {len(dataset)} lines, indices {lines[0]['index']}..{lines[-1]['index']}, "
          f"{min(widths)}-{max(widths)} px wide")


if __name__ == "__main__":
    main()
