"""
Benchmark CRAFT MLT-25K text detection with onnxruntime on the ONNX file inference4j runs.

Pre- and postprocessing follow the reference implementation (clovaai/CRAFT-pytorch, imgproc.py and
craft_utils.py, MIT license) with OpenCV: resize the longest side by mag_ratio 1.5 up to 1280 (bilinear), pad to
a multiple of 32, ImageNet mean/variance normalization, inference, then text/link thresholds (0.7 / 0.4 / low
text 0.4), connected components, per-component dilation and minimum-area boxes, scaled back to the input image.
inference4j's CraftTextDetector uses the same defaults. The craft-text-detector PyPI package is not used: it is
incompatible with recent torchvision releases.

Usage:
  python benchmarks/bench_craft_ort.py
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import (FIXTURES_DIR, ORT_FRAMEWORK, create_parser, finish, inference4j_model_file, ort_session,
                     run_benchmark)

import cv2
import numpy as np

REPO = "inference4j/craft-mlt-25k"
IMAGE_PATH = FIXTURES_DIR / "text.jpg"
SQUARE_SIZE = 1280
MAG_RATIO = 1.5
TEXT_THRESHOLD = 0.7
LINK_THRESHOLD = 0.4
LOW_TEXT = 0.4
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32) * 255.0
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32) * 255.0


def resize_aspect_ratio(img):
    height, width, channel = img.shape
    target_size = min(MAG_RATIO * max(height, width), SQUARE_SIZE)
    ratio = target_size / max(height, width)
    target_h, target_w = int(height * ratio), int(width * ratio)
    proc = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    h32 = target_h if target_h % 32 == 0 else target_h + (32 - target_h % 32)
    w32 = target_w if target_w % 32 == 0 else target_w + (32 - target_w % 32)
    resized = np.zeros((h32, w32, channel), dtype=np.float32)
    resized[:target_h, :target_w, :] = proc
    return resized, ratio


def det_boxes(textmap, linkmap):
    img_h, img_w = textmap.shape
    _, text_score = cv2.threshold(textmap, LOW_TEXT, 1, 0)
    _, link_score = cv2.threshold(linkmap, LINK_THRESHOLD, 1, 0)
    combined = np.clip(text_score + link_score, 0, 1)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(combined.astype(np.uint8), connectivity=4)
    boxes = []
    for k in range(1, n_labels):
        size = stats[k, cv2.CC_STAT_AREA]
        if size < 10:
            continue
        if np.max(textmap[labels == k]) < TEXT_THRESHOLD:
            continue
        segmap = np.zeros(textmap.shape, dtype=np.uint8)
        segmap[labels == k] = 255
        segmap[np.logical_and(link_score == 1, text_score == 0)] = 0
        x, y = stats[k, cv2.CC_STAT_LEFT], stats[k, cv2.CC_STAT_TOP]
        w, h = stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_HEIGHT]
        niter = int(math.sqrt(size * min(w, h) / (w * h)) * 2)
        sx, ex, sy, ey = max(x - niter, 0), min(x + w + niter + 1, img_w), max(y - niter, 0), min(y + h + niter + 1,
                                                                                               img_h)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1 + niter, 1 + niter))
        segmap[sy:ey, sx:ex] = cv2.dilate(segmap[sy:ey, sx:ex], kernel)
        contours = np.roll(np.array(np.where(segmap != 0)), 1, axis=0).transpose().reshape(-1, 2)
        box = cv2.boxPoints(cv2.minAreaRect(contours))
        bw, bh = np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[1] - box[2])
        if abs(1 - max(bw, bh) / (min(bw, bh) + 1e-5)) <= 0.1:
            l, r = contours[:, 0].min(), contours[:, 0].max()
            t, b = contours[:, 1].min(), contours[:, 1].max()
            box = np.array([[l, t], [r, t], [r, b], [l, b]], dtype=np.float32)
        box = np.roll(box, 4 - box.sum(axis=1).argmin(), 0)
        boxes.append(box)
    return boxes


def detect(session, image):
    resized, ratio = resize_aspect_ratio(image)
    x = ((resized - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
    score = session.run(["score_map"], {"input": x})[0][0]
    boxes = det_boxes(score[:, :, 0], score[:, :, 1])
    scale = (1 / ratio) * 2
    return [box * scale for box in boxes]


def main():
    parser = create_parser("Benchmark CRAFT text detection with onnxruntime")
    args = parser.parse_args()
    image = cv2.cvtColor(cv2.imread(str(IMAGE_PATH), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    result = run_benchmark(
        model_name="CRAFT MLT-25K",
        inference4j_model_id=REPO,
        task_type="text-detection",
        load_fn=lambda: ort_session(inference4j_model_file(REPO, "model.onnx")),
        infer_fn=lambda session: detect(session, image),
        input_description="text.jpg 853x480 (decoded), resized to 1280x720, padded to 1280x736; timed: "
                          "preprocessing, inference, box decoding (reference CRAFT postprocessing); "
                          "JPEG decoding excluded",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        framework=ORT_FRAMEWORK,
    )

    boxes = detect(ort_session(inference4j_model_file(REPO, "model.onnx")), image)
    print(f"\n  Verification: {len(boxes)} text region(s) -> {'PASS' if boxes else 'FAIL'}")
    finish(result, args)


if __name__ == "__main__":
    main()
