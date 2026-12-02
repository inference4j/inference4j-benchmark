"""
Benchmark YOLOv8n object detection using ultralytics.

Baseline for comparing against inference4j's YoloV8Detector.

Usage:
  python benchmarks/bench_yolov8.py
  python benchmarks/bench_yolov8.py --runs 10
  python benchmarks/bench_yolov8.py --json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import create_parser, run_benchmark, finish

from ultralytics import YOLO

MODEL_NAME = "yolov8n"
INFERENCE4J_MODEL_ID = "inference4j/yolov8n"
FIXTURES_DIR = Path(__file__).resolve().parent.parent.parent / "fixtures"
IMAGE_PATH = str(FIXTURES_DIR / "cat.jpg")


def main():
    parser = create_parser("Benchmark YOLOv8n object detection with ultralytics")
    args = parser.parse_args()

    def load_fn():
        return YOLO("yolov8n.pt")

    def infer_fn(model):
        return model.predict(source=IMAGE_PATH, device="cpu", verbose=False)

    result = run_benchmark(
        model_name=MODEL_NAME,
        inference4j_model_id=INFERENCE4J_MODEL_ID,
        task_type="object-detection",
        load_fn=load_fn,
        infer_fn=infer_fn,
        input_description="cat.jpg (640x640)",
        warmup=args.warmup,
        runs=args.runs,
        device="cpu",
        framework="ultralytics",
    )

    # Verification
    model = YOLO("yolov8n.pt")
    results = model.predict(source=IMAGE_PATH, device="cpu", verbose=False)
    detected_classes = [results[0].names[int(cls)] for cls in results[0].boxes.cls]
    passed = "cat" in detected_classes
    print(f"\n  Verification: detected={detected_classes}, "
          f"expected 'cat' in list -> {'PASS' if passed else 'FAIL'}")

    finish(result, args)


if __name__ == "__main__":
    main()
