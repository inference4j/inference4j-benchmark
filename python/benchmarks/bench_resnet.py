"""
Benchmark ResNet-50 image classification using HuggingFace transformers.

Baseline for comparing against inference4j's ResNetClassifier.

Usage:
  python benchmarks/bench_resnet.py
  python benchmarks/bench_resnet.py --runs 10
  python benchmarks/bench_resnet.py --json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import create_parser, run_benchmark, finish, pin_torch_threads

from PIL import Image
from transformers import pipeline

MODEL_NAME = "microsoft/resnet-50"
INFERENCE4J_MODEL_ID = "inference4j/resnet50-v1-7"
FIXTURES_DIR = Path(__file__).resolve().parent.parent.parent / "fixtures"
IMAGE_PATH = FIXTURES_DIR / "cat.jpg"


def main():
    parser = create_parser("Benchmark ResNet-50 image classification")
    args = parser.parse_args()
    pin_torch_threads()

    image = Image.open(IMAGE_PATH).convert("RGB")

    def load_fn():
        return pipeline("image-classification", model=MODEL_NAME, device="cpu")

    def infer_fn(model):
        return model(image)

    result = run_benchmark(
        model_name=MODEL_NAME,
        inference4j_model_id=INFERENCE4J_MODEL_ID,
        task_type="image-classification",
        load_fn=load_fn,
        infer_fn=infer_fn,
        input_description="cat.jpg (decoded), microsoft/resnet-50 (PyTorch, ResNet v1.5); timed: "
                          "transformers pipeline call (preprocessing, inference, top-5); JPEG decoding excluded",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        device="cpu",
        framework="huggingface",
    )

    # Verification
    classifier = pipeline("image-classification", model=MODEL_NAME, device="cpu")
    output = classifier(image)
    top_label = output[0]["label"].lower()
    passed = "tabby" in top_label or "tiger cat" in top_label
    print(f"\n  Verification: top_label={output[0]['label']}, "
          f"expected 'tabby' or 'tiger cat' -> {'PASS' if passed else 'FAIL'}")

    finish(result, args)


if __name__ == "__main__":
    main()
