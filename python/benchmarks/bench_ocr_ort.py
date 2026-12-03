"""
Benchmark the PP-OCRv6 tiny OCR pipeline (text detection + recognition) with onnxruntime on the ONNX files
inference4j runs.

Same steps as inference4j's OcrPipeline built from PaddleTextDetector.tiny() and PaddleTextRecognizer.tiny(),
which follow PaddleOCR's reference code; this script uses PaddleOCR's own Python routines for them (OpenCV and
pyclipper):
- detection: RGB, side lengths rounded to multiples of 32 (853x480 -> 864x480, OpenCV bilinear), ImageNet
  normalization, inference, DBPostProcess (threshold 0.3, box threshold 0.6, unclip ratio 1.5, at most 3000
  candidates, quadrilateral boxes), PaddleOCR's sorted_boxes reading order;
- per line: minimum-area rectangle crop with a perspective warp (bicubic, replicated border), rotated when it is
  at least 1.5 times taller than wide;
- recognition: height 48, width from the aspect ratio (at least 320), (x / 127.5) - 1 normalization, right
  zero padding, inference, CTC greedy decoding with the dictionary from inference.yml, mean character
  confidence. Lines are recognized one at a time, as inference4j does.

Usage:
  python benchmarks/bench_ocr_ort.py
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import ORT_FRAMEWORK, create_parser, finish, inference4j_model_file, ort_session, run_benchmark
from benchmarks.inputs import TEXT_IMAGE

import cv2
import numpy as np
import pyclipper
import yaml

DET_REPO = "inference4j/pp-ocrv6-tiny-det"
REC_REPO = "inference4j/pp-ocrv6-tiny-rec"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
THRESHOLD, BOX_THRESHOLD, UNCLIP_RATIO, MAX_CANDIDATES, MIN_SIZE = 0.3, 0.6, 1.5, 3000, 3
MIN_SIDE, MAX_SIDE = 64, 4000
REC_HEIGHT, REC_MIN_WIDTH, REC_MAX_WIDTH = 48, 320, 3200


def load():
    det = ort_session(inference4j_model_file(DET_REPO, "model.onnx"))
    rec = ort_session(inference4j_model_file(REC_REPO, "model.onnx"))
    post = yaml.safe_load(inference4j_model_file(REC_REPO, "inference.yml").read_text(encoding="utf-8"))["PostProcess"]
    characters = [""] + [str(c) for c in post["character_dict"]]
    if post.get("use_space_char", True):
        characters.append(" ")
    return det, rec, characters


# --- detection (PaddleOCR DetResizeForTest limit_type "min" + DBPostProcess) ---

def det_resize(image):
    h, w = image.shape[:2]
    ratio = MIN_SIDE / min(h, w) if min(h, w) < MIN_SIDE else 1.0
    rh, rw = int(h * ratio), int(w * ratio)
    if max(rh, rw) > MAX_SIDE:
        shrink = MAX_SIDE / max(rh, rw)
        rh, rw = int(rh * shrink), int(rw * shrink)
    rh = max(int(round(rh / 32) * 32), 32)
    rw = max(int(round(rw / 32) * 32), 32)
    return cv2.resize(image, (rw, rh))


def get_mini_boxes(contour):
    box = cv2.minAreaRect(contour)
    points = sorted(list(cv2.boxPoints(box)), key=lambda x: x[0])
    i1, i4 = (0, 1) if points[1][1] > points[0][1] else (1, 0)
    i2, i3 = (2, 3) if points[3][1] > points[2][1] else (3, 2)
    return np.array([points[i1], points[i2], points[i3], points[i4]]), min(box[1])


def box_score_fast(bitmap, box):
    h, w = bitmap.shape[:2]
    box = box.copy()
    xmin = np.clip(np.floor(box[:, 0].min()).astype(np.int32), 0, w - 1)
    xmax = np.clip(np.ceil(box[:, 0].max()).astype(np.int32), 0, w - 1)
    ymin = np.clip(np.floor(box[:, 1].min()).astype(np.int32), 0, h - 1)
    ymax = np.clip(np.ceil(box[:, 1].max()).astype(np.int32), 0, h - 1)
    mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
    box[:, 0] -= xmin
    box[:, 1] -= ymin
    cv2.fillPoly(mask, box.reshape(1, -1, 2).astype(np.int32), 1)
    return cv2.mean(bitmap[ymin:ymax + 1, xmin:xmax + 1], mask)[0]


def unclip(box):
    poly = box.astype(np.float64)
    area = abs(cv2.contourArea(poly.astype(np.float32)))
    length = cv2.arcLength(poly.astype(np.float32), True)
    offset = pyclipper.PyclipperOffset()
    offset.AddPath(box.tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    return np.array(offset.Execute(area * UNCLIP_RATIO / length))


def db_postprocess(pred, dest_w, dest_h):
    h, w = pred.shape
    contours, _ = cv2.findContours(((pred > THRESHOLD) * 255).astype(np.uint8), cv2.RETR_LIST,
                                   cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours[:MAX_CANDIDATES]:
        points, sside = get_mini_boxes(contour)
        if sside < MIN_SIZE:
            continue
        if box_score_fast(pred, points.reshape(-1, 2)) < BOX_THRESHOLD:
            continue
        expanded = unclip(points)
        if len(expanded) != 1:
            continue
        box, sside = get_mini_boxes(expanded.reshape(-1, 1, 2))
        if sside < MIN_SIZE + 2:
            continue
        box[:, 0] = np.clip(np.round(box[:, 0] / w * dest_w), 0, dest_w)
        box[:, 1] = np.clip(np.round(box[:, 1] / h * dest_h), 0, dest_h)
        boxes.append(box.astype(np.float32))
    return boxes


def sorted_boxes(boxes):
    """PaddleOCR's reading order: top to bottom, then left to right within 10 pixels of height."""
    order = sorted(boxes, key=lambda b: (b[0][1], b[0][0]))
    for i in range(len(order) - 1):
        for j in range(i, -1, -1):
            if abs(order[j + 1][0][1] - order[j][0][1]) < 10 and order[j + 1][0][0] < order[j][0][0]:
                order[j], order[j + 1] = order[j + 1], order[j]
            else:
                break
    return order


def detect(det, image):
    resized = det_resize(image)
    x = ((resized.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
    pred = det.run(None, {det.get_inputs()[0].name: x})[0]
    return sorted_boxes(db_postprocess(pred[0, 0], image.shape[1], image.shape[0]))


# --- crop and recognition ---

def crop(image, box):
    points, _ = get_mini_boxes(box.astype(np.int32).reshape(-1, 1, 2))
    points = points.astype(np.float32)
    w = int(max(np.linalg.norm(points[0] - points[1]), np.linalg.norm(points[2] - points[3])))
    h = int(max(np.linalg.norm(points[0] - points[3]), np.linalg.norm(points[1] - points[2])))
    target = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    out = cv2.warpPerspective(image, cv2.getPerspectiveTransform(points, target), (w, h),
                              borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
    return np.rot90(out) if out.shape[0] >= out.shape[1] * 1.5 else out


def recognize(rec, characters, line):
    h, w = line.shape[:2]
    ratio = w / h
    input_w = int(REC_HEIGHT * max(REC_MIN_WIDTH / REC_HEIGHT, ratio))
    if input_w > REC_MAX_WIDTH:
        input_w = resized_w = REC_MAX_WIDTH
    else:
        resized_w = min(int(math.ceil(REC_HEIGHT * ratio)), input_w)
    resized = cv2.resize(np.ascontiguousarray(line), (max(1, resized_w), REC_HEIGHT)).astype(np.float32)
    x = np.zeros((1, 3, REC_HEIGHT, input_w), dtype=np.float32)
    x[0, :, :, :resized.shape[1]] = (resized / 127.5 - 1.0).transpose(2, 0, 1)
    probs = rec.run(None, {rec.get_inputs()[0].name: x})[0][0]
    best = probs.argmax(axis=1)
    keep = np.ones(len(best), dtype=bool)
    keep[1:] = best[1:] != best[:-1]
    keep &= best != 0
    text = "".join(characters[i] for i in best[keep])
    confidence = float(probs[np.arange(len(best)), best][keep].mean()) if keep.any() else 0.0
    return text, confidence


def read(bundle, image):
    det, rec, characters = bundle
    lines = []
    for box in detect(det, image):
        text, confidence = recognize(rec, characters, crop(image, box))
        if text:
            lines.append((text, confidence, box))
    return lines


def main():
    parser = create_parser("Benchmark the PP-OCRv6 tiny OCR pipeline with onnxruntime")
    args = parser.parse_args()
    image = cv2.cvtColor(cv2.imread(str(TEXT_IMAGE), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    result = run_benchmark(
        model_name="PP-OCRv6 tiny (det + rec)",
        inference4j_model_id=DET_REPO,
        task_type="ocr",
        load_fn=load,
        infer_fn=lambda bundle: read(bundle, image),
        input_description="text.jpg 853x480 (decoded); timed: detection (resize to 864x480, inference, DB "
                          "postprocessing), reading order, one crop and one recognition call per line, CTC "
                          "decoding; JPEG decoding excluded",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        framework=ORT_FRAMEWORK,
    )

    lines = read(load(), image)
    for text, confidence, _ in lines:
        print(f"  {confidence:.3f}  {text}")
    print(f"\n  Verification: {len(lines)} line(s) -> {'PASS' if lines else 'FAIL'}")
    finish(result, args)


if __name__ == "__main__":
    main()
