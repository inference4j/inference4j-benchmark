# Note: YOLO26 not available in HF Transformers. Using RT-DETR as comparable transformer-based detector.
"""
Benchmark RT-DETR object detection using HuggingFace transformers.

RT-DETR is used as a comparable transformer-based detector since YOLO26
is not yet available in HuggingFace Transformers.

Baseline for comparing against inference4j's Yolo26Detector.

Usage:
  python benchmarks/bench_yolo26.py
  python benchmarks/bench_yolo26.py --runs 10
  python benchmarks/bench_yolo26.py --json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import create_parser, run_benchmark, finish

from PIL import Image
from transformers import pipeline

MODEL_NAME = "PekingU/rtdetr_r50vd"
INFERENCE4J_MODEL_ID = "inference4j/yolo26n"
FIXTURES_DIR = Path(__file__).resolve().parent.parent.parent / "fixtures"
IMAGE_PATH = FIXTURES_DIR / "cat.jpg"


def main():
    parser = create_parser("Benchmark RT-DETR object detection (proxy for YOLO26)")
    args = parser.parse_args()

    image = Image.open(IMAGE_PATH).convert("RGB")

    def load_fn():
        return pipeline("object-detection", model=MODEL_NAME, device="cpu")

    def infer_fn(model):
        return model(image)

    result = run_benchmark(
        model_name=MODEL_NAME,
        inference4j_model_id=INFERENCE4J_MODEL_ID,
        task_type="object-detection",
        load_fn=load_fn,
        infer_fn=infer_fn,
        input_description="cat.jpg",
        warmup=args.warmup,
        runs=args.runs,
        device="cpu",
        framework="huggingface",
    )

    # Verification
    detector = pipeline("object-detection", model=MODEL_NAME, device="cpu")
    output = detector(image)
    detected_labels = [det["label"].lower() for det in output]
    passed = "cat" in detected_labels
    print(f"\n  Verification: detected={detected_labels}, "
          f"expected 'cat' in list -> {'PASS' if passed else 'FAIL'}")

    finish(result, args)


if __name__ == "__main__":
    main()
