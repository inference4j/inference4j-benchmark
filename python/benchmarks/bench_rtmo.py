"""
Benchmark RTMO-s pose estimation with rtmlib, the lightweight Python runtime for OpenMMLab's RTM models.

MMPose, RTMO's original library, needs mmcv built from source, so this run uses rtmlib (`RTMO` class) instead:
its own letterbox and NMS on onnxruntime. rtmlib's default RTMO checkpoint is trained on Body7; to compare the
same graph it loads the COCO ONNX file inference4j runs, with the thresholds of inference4j's defaults (score 0.5,
NMS IoU 0.65). rtmlib creates its onnxruntime session without thread settings, so the script replaces it with one
using the shared 4 / 1 threads.

Usage:
  python benchmarks/bench_rtmo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import create_parser, finish, inference4j_model_file, ort_session, run_benchmark
from benchmarks.inputs import PERSON_IMAGE

import cv2
import numpy as np
from rtmlib import RTMO

REPO = "inference4j/rtmo-s-coco"


def load():
    path = inference4j_model_file(REPO, "model.onnx")
    model = RTMO(str(path), model_input_size=(640, 640), nms_thr=0.65, score_thr=0.5, backend="onnxruntime",
                 device="cpu")
    model.session = ort_session(path)
    return model


def main():
    parser = create_parser("Benchmark RTMO-s pose estimation with rtmlib")
    args = parser.parse_args()
    image = cv2.imread(str(PERSON_IMAGE), cv2.IMREAD_COLOR)

    result = run_benchmark(
        model_name="RTMO-s",
        inference4j_model_id=REPO,
        task_type="pose-estimation",
        load_fn=load,
        infer_fn=lambda model: model(image),
        input_description="skier.jpg 640x425 (decoded); timed: rtmlib RTMO call (letterbox, inference, NMS, "
                          "keypoint scaling) on the inference4j ONNX file; JPEG decoding excluded",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        framework="rtmlib",
    )

    keypoints, scores = load()(image)
    people = int((scores.max(axis=1) > 0).sum()) if scores.size else 0
    print(f"  keypoints {keypoints.shape}, mean keypoint score {float(np.mean(scores)):.3f}")
    print(f"\n  Verification: {people} pose(s) -> {'PASS' if people == 1 else 'FAIL'}")
    finish(result, args)


if __name__ == "__main__":
    main()
