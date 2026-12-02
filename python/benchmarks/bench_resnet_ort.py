"""
Benchmark ResNet-50 v1 (resnet50-v1-7) image classification with onnxruntime on the ONNX file inference4j runs.

Same steps as inference4j's ResNetClassifier: resize to 224x224 (bilinear), ImageNet mean/std normalization,
NCHW tensor, inference, softmax, top 5.

Usage:
  python benchmarks/bench_resnet_ort.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import (FIXTURES_DIR, ORT_FRAMEWORK, create_parser, finish, inference4j_model_file, ort_session,
                     run_benchmark)

import numpy as np
from PIL import Image

REPO = "inference4j/resnet50-v1-7"
IMAGE_PATH = FIXTURES_DIR / "cat.jpg"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CAT_CLASS_INDICES = set(range(281, 286))


def classify(session, image, top_k=5):
    resized = image.resize((224, 224), Image.BILINEAR)
    x = (np.asarray(resized, dtype=np.float32) / 255.0 - MEAN) / STD
    x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
    logits = session.run(None, {session.get_inputs()[0].name: x})[0][0]
    exp = np.exp(logits - logits.max())
    probs = exp / exp.sum()
    top = np.argsort(-probs)[:top_k]
    return [(int(i), float(probs[i])) for i in top]


def main():
    parser = create_parser("Benchmark ResNet-50 with onnxruntime")
    args = parser.parse_args()
    image = Image.open(IMAGE_PATH).convert("RGB")

    result = run_benchmark(
        model_name="ResNet-50",
        inference4j_model_id=REPO,
        task_type="image-classification",
        load_fn=lambda: ort_session(inference4j_model_file(REPO, "model.onnx")),
        infer_fn=lambda session: classify(session, image),
        input_description="cat.jpg (decoded), 224x224 NCHW; timed: preprocessing (Pillow resize, normalize), "
                          "inference, softmax, top-5; JPEG decoding excluded",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        framework=ORT_FRAMEWORK,
    )

    top = classify(ort_session(inference4j_model_file(REPO, "model.onnx")), image)[0][0]
    print(f"\n  Verification: top_class={top}, expected in {sorted(CAT_CLASS_INDICES)} -> "
          f"{'PASS' if top in CAT_CLASS_INDICES else 'FAIL'}")
    finish(result, args)


if __name__ == "__main__":
    main()
