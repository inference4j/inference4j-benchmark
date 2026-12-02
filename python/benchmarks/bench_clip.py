"""
Benchmark CLIP zero-shot image classification using HuggingFace transformers.

Baseline for comparing against inference4j's ClipClassifier.

Usage:
  python benchmarks/bench_clip.py
  python benchmarks/bench_clip.py --runs 10
  python benchmarks/bench_clip.py --json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import create_parser, run_benchmark, finish, pin_torch_threads

from PIL import Image
from transformers import pipeline

MODEL_NAME = "openai/clip-vit-base-patch32"
INFERENCE4J_MODEL_ID = "inference4j/clip-vit-base-patch32"
CANDIDATE_LABELS = ["a photo of a cat", "a photo of a dog", "a photo of a car"]
FIXTURES_DIR = Path(__file__).resolve().parent.parent.parent / "fixtures"
IMAGE_PATH = FIXTURES_DIR / "cat.jpg"


def main():
    parser = create_parser("Benchmark CLIP zero-shot image classification")
    args = parser.parse_args()
    pin_torch_threads()

    image = Image.open(IMAGE_PATH).convert("RGB")

    def load_fn():
        return pipeline(
            "zero-shot-image-classification",
            model=MODEL_NAME,
            device="cpu",
        )

    def infer_fn(model):
        return model(image, candidate_labels=CANDIDATE_LABELS)

    result = run_benchmark(
        model_name=MODEL_NAME,
        inference4j_model_id=INFERENCE4J_MODEL_ID,
        task_type="zero-shot-image-classification",
        load_fn=load_fn,
        infer_fn=infer_fn,
        input_description="cat.jpg (decoded) + 3 candidate labels; timed: transformers pipeline call "
                          "(preprocessing, image and text encoders, softmax); JPEG decoding excluded",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        device="cpu",
        framework="huggingface",
    )

    # Verification
    classifier = pipeline(
        "zero-shot-image-classification",
        model=MODEL_NAME,
        device="cpu",
    )
    output = classifier(image, candidate_labels=CANDIDATE_LABELS)
    top_label = output[0]["label"]
    passed = "cat" in top_label.lower()
    print(f"\n  Verification: top_label={top_label}, "
          f"expected 'cat' in label -> {'PASS' if passed else 'FAIL'}")

    finish(result, args)


if __name__ == "__main__":
    main()
