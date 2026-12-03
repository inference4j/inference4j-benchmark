"""
Benchmark RTMO-s pose estimation with onnxruntime on the ONNX file inference4j runs.

Same steps as inference4j's RtmoPoseDetector.s() with its defaults: top-left letterbox to 640x640 (OpenCV
bilinear resize, padding 114, raw BGR 0-255), inference, keep rows scoring above 0.1 and the 0.5 confidence
threshold, boxes mapped back to the image and clamped, non-maximum suppression at IoU 0.65 (at most 50 people),
keypoints divided by the letterbox scale. The graph already decodes boxes and keypoints.

Usage:
  python benchmarks/bench_rtmo_ort.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import ORT_FRAMEWORK, create_parser, finish, inference4j_model_file, ort_session, run_benchmark
from benchmarks.inputs import PERSON_IMAGE

import cv2
import numpy as np

REPO = "inference4j/rtmo-s-coco"
SIZE = 640
MODEL_SCORE_THRESHOLD = 0.1
CONFIDENCE_THRESHOLD = 0.5
IOU_THRESHOLD = 0.65
MAX_POSES = 50


def nms(boxes, scores, iou_threshold, max_keep):
    """Greedy NMS over boxes sorted by descending score; returns kept indices."""
    keep = []
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    suppressed = np.zeros(len(boxes), dtype=bool)
    for i in range(len(boxes)):
        if suppressed[i]:
            continue
        keep.append(i)
        if len(keep) >= max_keep:
            break
        xx1 = np.maximum(boxes[i, 0], boxes[:, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[:, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[:, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[:, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / np.maximum(areas[i] + areas - inter, 1e-9)
        suppressed |= iou > iou_threshold
    return keep


def detect(session, image_bgr):
    h, w = image_bgr.shape[:2]
    scale = min(SIZE / w, SIZE / h)
    sw, sh = int(w * scale), int(h * scale)
    canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
    canvas[:sh, :sw] = cv2.resize(image_bgr, (sw, sh), interpolation=cv2.INTER_LINEAR)
    x = canvas.transpose(2, 0, 1)[None].astype(np.float32)
    dets, kpts = session.run(None, {session.get_inputs()[0].name: x})
    dets, kpts = dets[0], kpts[0]
    scores = dets[:, 4]
    rows = np.where((scores > MODEL_SCORE_THRESHOLD) & (scores >= CONFIDENCE_THRESHOLD))[0]
    rows = rows[np.argsort(-scores[rows], kind="stable")]
    boxes = dets[rows, :4] / scale
    boxes[:, 0::2] = boxes[:, 0::2].clip(0, w)
    boxes[:, 1::2] = boxes[:, 1::2].clip(0, h)
    kept = nms(boxes, scores[rows], IOU_THRESHOLD, MAX_POSES)
    poses = []
    for k in kept:
        points = kpts[rows[k]].copy()
        points[:, :2] /= scale
        poses.append((boxes[k], float(scores[rows[k]]), points))
    return poses


def main():
    parser = create_parser("Benchmark RTMO-s pose estimation with onnxruntime")
    args = parser.parse_args()
    image = cv2.imread(str(PERSON_IMAGE), cv2.IMREAD_COLOR)

    result = run_benchmark(
        model_name="RTMO-s",
        inference4j_model_id=REPO,
        task_type="pose-estimation",
        load_fn=lambda: ort_session(inference4j_model_file(REPO, "model.onnx")),
        infer_fn=lambda session: detect(session, image),
        input_description="skier.jpg 640x425 (decoded), top-left letterbox to 640x640; timed: letterbox, "
                          "inference, score filter, NMS, keypoint mapping; JPEG decoding excluded",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        framework=ORT_FRAMEWORK,
    )

    poses = detect(ort_session(inference4j_model_file(REPO, "model.onnx")), image)
    for box, score, _ in poses:
        print(f"  person score={score:.3f} box={[round(float(v), 1) for v in box]}")
    print(f"\n  Verification: {len(poses)} pose(s) -> {'PASS' if len(poses) == 1 else 'FAIL'}")
    finish(result, args)


if __name__ == "__main__":
    main()
