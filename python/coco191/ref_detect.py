"""Python reference detections for issue #191, on the same ONNX files inference4j runs.

Each model uses its authors' pre- and post-processing (copied from, or calling, the upstream code), run through
onnxruntime with 4 intra-op threads. Writes COCO-format results (category ids are COCO-91 ids).

Variants: "ref" is the authors' pipeline. Other variants are diagnostics that swap one step at a time to explain a
gap between inference4j and the reference.

Usage:
  python coco191/ref_detect.py --model dfine-small --variant ref --list ../results/coco191/val2017-subset-500.tsv \
      --image-dir DIR --out FILE.json [--conf 0.025] [--max-det 100]
"""
import argparse
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

from coco_ids import COCO80_TO_91

# The inference4j model cache: INFERENCE4J_CACHE_DIR if set (as in inference4j), else ~/.cache/inference4j.
CACHE = Path(os.environ.get("INFERENCE4J_CACHE_DIR") or Path.home() / ".cache" / "inference4j")

MODELS = {
    # key: (repo, family, input size)
    "dfine-nano": ("inference4j/dfine-nano-coco", "detr", 640),
    "dfine-small": ("inference4j/dfine-small-coco", "detr", 640),
    "dfine-medium": ("inference4j/dfine-medium-coco", "detr", 640),
    "dfine-large": ("inference4j/dfine-large-coco", "detr", 640),
    "rtdetr-v2": ("inference4j/rtdetr-v2-r18vd", "detr", 640),
    "yolox-nano": ("inference4j/yolox-nano", "yolox", 416),
    "yolox-tiny": ("inference4j/yolox-tiny", "yolox", 416),
    "yolox-s": ("inference4j/yolox-s", "yolox", 640),
    "picodet-s": ("inference4j/picodet-s", "picodet", 416),
    "picodet-m": ("inference4j/picodet-m", "picodet", 416),
    "yolo26n": ("inference4j/yolo26n", "yolo26", 640),
    "yolov8n": ("inference4j/yolov8n", "yolov8", 640),
}


def model_path(repo: str) -> Path:
    """The model.onnx inference4j resolved: the hub snapshot of refs/main, else the legacy cache folder."""
    hub = CACHE / "hub" / ("models--" + repo.replace("/", "--"))
    ref = hub / "refs" / "main"
    if ref.exists():
        p = hub / "snapshots" / ref.read_text().strip() / "model.onnx"
        if p.exists():
            return p
    p = CACHE / repo / "model.onnx"
    if p.exists():
        return p
    raise FileNotFoundError(repo)


def session(path: Path) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def read_bgr(path: str) -> np.ndarray:
    # Ignore EXIF orientation: COCO boxes are in stored-pixel coordinates, and Java ImageIO ignores it too
    return cv2.imread(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)


def read_pil(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


# ---------------------------------------------------------------- DETR family (D-FINE, RT-DETRv2)
# HuggingFace RTDetrImageProcessor (the processor of ustc-community/dfine-* and PekingU/rtdetr_v2_r18vd):
# resize to 640 x 640 with Pillow bilinear, rescale 1/255, no normalization; post_process_object_detection with
# use_focal_loss=True (sigmoid, top-300 over query x class, score > threshold). Called from transformers itself.

def detr(sess, path, size, conf, max_det, variant):
    import torch
    from transformers import RTDetrImageProcessor
    proc = detr.proc = getattr(detr, "proc", None) or RTDetrImageProcessor(
        do_resize=True, size={"height": size, "width": size}, resample=2, do_rescale=True,
        rescale_factor=1 / 255, do_normalize=False)
    img = read_pil(path)
    pv = proc(images=img, return_tensors="np")["pixel_values"].astype(np.float32)
    logits, boxes = sess.run(None, {sess.get_inputs()[0].name: pv})
    out = SimpleNamespace(logits=torch.from_numpy(logits), pred_boxes=torch.from_numpy(boxes))
    r = proc.post_process_object_detection(out, threshold=conf, target_sizes=[(img.height, img.width)],
                                           use_focal_loss=True)[0]
    return [(b.tolist(), float(s), int(l)) for s, l, b in
            zip(r["scores"][:max_det], r["labels"][:max_det], r["boxes"][:max_det])]


# ---------------------------------------------------------------- YOLOX
# Verbatim from Megvii-BaseDetection/YOLOX: yolox/data/data_augment.py::preproc,
# yolox/utils/demo_utils.py::demo_postprocess, nms, multiclass_nms_class_agnostic (the ONNXRuntime demo's
# defaults: class-agnostic, IoU 0.45).

def yolox_preproc(img, input_size, swap=(2, 0, 1)):
    padded_img = np.ones((input_size[0], input_size[1], 3), dtype=np.uint8) * 114
    r = min(input_size[0] / img.shape[0], input_size[1] / img.shape[1])
    resized_img = cv2.resize(img, (int(img.shape[1] * r), int(img.shape[0] * r)),
                             interpolation=cv2.INTER_LINEAR).astype(np.uint8)
    padded_img[: int(img.shape[0] * r), : int(img.shape[1] * r)] = resized_img
    padded_img = padded_img.transpose(swap)
    padded_img = np.ascontiguousarray(padded_img, dtype=np.float32)
    return padded_img, r


def yolox_demo_postprocess(outputs, img_size):
    grids, expanded_strides = [], []
    strides = [8, 16, 32]
    hsizes = [img_size[0] // stride for stride in strides]
    wsizes = [img_size[1] // stride for stride in strides]
    for hsize, wsize, stride in zip(hsizes, wsizes, strides):
        xv, yv = np.meshgrid(np.arange(wsize), np.arange(hsize))
        grid = np.stack((xv, yv), 2).reshape(1, -1, 2)
        grids.append(grid)
        shape = grid.shape[:2]
        expanded_strides.append(np.full((*shape, 1), stride))
    grids = np.concatenate(grids, 1)
    expanded_strides = np.concatenate(expanded_strides, 1)
    outputs[..., :2] = (outputs[..., :2] + grids) * expanded_strides
    outputs[..., 2:4] = np.exp(outputs[..., 2:4]) * expanded_strides
    return outputs


def yolox_nms(boxes, scores, nms_thr):
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= nms_thr)[0]
        order = order[inds + 1]
    return keep


def yolox_multiclass_nms_class_agnostic(boxes, scores, nms_thr, score_thr):
    cls_inds = scores.argmax(1)
    cls_scores = scores[np.arange(len(cls_inds)), cls_inds]
    valid_score_mask = cls_scores > score_thr
    if valid_score_mask.sum() == 0:
        return None
    valid_scores = cls_scores[valid_score_mask]
    valid_boxes = boxes[valid_score_mask]
    valid_cls_inds = cls_inds[valid_score_mask]
    keep = yolox_nms(valid_boxes, valid_scores, nms_thr)
    if keep:
        return np.concatenate([valid_boxes[keep], valid_scores[keep, None], valid_cls_inds[keep, None]], 1)
    return None


def yolox(sess, path, size, conf, max_det, variant, iou=0.45):
    img = read_bgr(path)
    x, ratio = yolox_preproc(img, (size, size))
    output = sess.run(None, {sess.get_inputs()[0].name: x[None, :, :, :]})
    predictions = yolox_demo_postprocess(output[0], (size, size))[0]
    boxes = predictions[:, :4]
    scores = predictions[:, 4:5] * predictions[:, 5:]
    boxes_xyxy = np.ones_like(boxes)
    boxes_xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.
    boxes_xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.
    boxes_xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.
    boxes_xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.
    boxes_xyxy /= ratio
    dets = yolox_multiclass_nms_class_agnostic(boxes_xyxy, scores, nms_thr=iou, score_thr=conf)
    if dets is None:
        return []
    dets = dets[np.argsort(-dets[:, 4], kind="stable")][:max_det]
    return [(d[:4].tolist(), float(d[4]), int(d[5])) for d in dets]


# ---------------------------------------------------------------- PP-PicoDet
# PaddleDetection configs/picodet/_base_/picodet_416_reader.yml TestReader: Decode (RGB), Resize 416 x 416
# keep_ratio False interp 2 (cv2 INTER_CUBIC, called with fx/fy as ppdet/data/transform/operators.py does),
# NormalizeImage ImageNet mean/std after /255, Permute. Decode: PicoHeadV2 (ppdet/modeling/heads/pico_head.py)
# with the integral distribution (8 bins) and MultiClassNMS from picodet_v2.yml: class-aware, IoU 0.6, score >
# threshold, top 1000 per class, keep top 100. (The exporter verified this numpy decode against the in-graph NMS.)

PICO_STRIDES = (8, 16, 32, 64)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def greedy_nms(boxes, scores, thr):
    """Plain greedy NMS without the +1 pixel convention."""
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort(kind="stable")[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        ovr = inter / np.maximum(areas[i] + areas[order[1:]] - inter, 1e-10)
        order = order[1:][ovr <= thr]
    return keep


def picodet(sess, path, size, conf, max_det, variant, iou=0.6):
    bgr = read_bgr(path)
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    im = cv2.resize(rgb, None, None, fx=size / w, fy=size / h, interpolation=cv2.INTER_CUBIC)
    im = (im.astype(np.float32) / 255.0 - MEAN) / STD
    x = np.ascontiguousarray(im.transpose(2, 0, 1)[None], dtype=np.float32)
    outs = sess.run(None, {sess.get_inputs()[0].name: x})
    all_scores, all_boxes = [], []
    for level, stride in enumerate(PICO_STRIDES):
        cells = (size + stride - 1) // stride
        scores = outs[level][0]
        dist = outs[len(PICO_STRIDES) + level][0].reshape(-1, 4, 8)
        p = np.exp(dist - dist.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        d = (p * np.arange(8)).sum(-1) * stride
        yv, xv = np.meshgrid(np.arange(cells), np.arange(cells), indexing="ij")
        cx = (xv.reshape(-1) + 0.5) * stride
        cy = (yv.reshape(-1) + 0.5) * stride
        boxes = np.stack([cx - d[:, 0], cy - d[:, 1], cx + d[:, 2], cy + d[:, 3]], 1)
        all_scores.append(scores)
        all_boxes.append(boxes)
    scores = np.concatenate(all_scores)
    boxes = np.concatenate(all_boxes) / np.array([size / w, size / h, size / w, size / h], np.float32)
    dets = []
    for c in range(scores.shape[1]):
        s = scores[:, c]
        idx = np.where(s > conf)[0]
        if not idx.size:
            continue
        idx = idx[np.argsort(-s[idx], kind="stable")][:1000]
        for k in greedy_nms(boxes[idx], s[idx], iou):
            dets.append((boxes[idx[k]].tolist(), float(s[idx[k]]), c))
    dets.sort(key=lambda t: -t[1])
    return dets[:max_det]


# ---------------------------------------------------------------- Ultralytics (YOLOv8n, YOLO26n)
# ultralytics 8.4: LetterBox (centered, 114 padding, cv2 INTER_LINEAR), BGR -> RGB, /255. YOLOv8: ops
# non_max_suppression (class-aware unless agnostic, best class per box) and scale_boxes. YOLO26 (end-to-end):
# the head's get_topk_index on sigmoid scores (top-k over query x class pairs), then conf filter and max_det.

def letterbox_rgb(bgr, size, interpolation=cv2.INTER_LINEAR):
    from ultralytics.data.augment import LetterBox
    lb = LetterBox(new_shape=(size, size), auto=False, stride=32, interpolation=interpolation)(image=bgr)
    x = lb[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(x)


def yolov8(sess, path, size, conf, max_det, variant, iou=0.7):
    import torch
    from ultralytics.utils.nms import non_max_suppression
    from ultralytics.utils.ops import scale_boxes
    bgr = read_bgr(path)
    # Diagnostic "agnostic-nearest": nearest-neighbour letterbox resize, as Java2D drawImage does without hints
    x = letterbox_rgb(bgr, size, cv2.INTER_NEAREST if variant.endswith("nearest") else cv2.INTER_LINEAR)
    pred = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    agnostic = variant.startswith("agnostic")
    det = non_max_suppression(torch.from_numpy(pred), conf_thres=conf, iou_thres=iou, agnostic=agnostic,
                              max_det=max_det)[0]
    det[:, :4] = scale_boxes((size, size), det[:, :4], bgr.shape[:2])
    return [(d[:4].tolist(), float(d[4]), int(d[5])) for d in det]


def yolo26(sess, path, size, conf, max_det, variant):
    import torch
    from ultralytics.utils.ops import scale_boxes
    if variant in ("stretch", "stretch-bestclass"):
        # onnx-community/yolo26n-ONNX preprocessor_config.json: YolosImageProcessor, 640 x 640 resize, Pillow
        # bilinear (resample 2), /255, no padding
        img = read_pil(path)
        W, H = img.size
        x = np.asarray(img.resize((size, size), Image.BILINEAR), np.float32) / 255.0
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        shape = (H, W)
    else:
        bgr = read_bgr(path)
        shape = bgr.shape[:2]
        x = letterbox_rgb(bgr, size)
    logits, boxes = sess.run(None, {sess.get_inputs()[0].name: x})
    scores = 1 / (1 + np.exp(-logits[0].astype(np.float64)))   # [300, 80]
    nc = scores.shape[1]
    if variant == "stretch-bestclass":
        cls = scores.argmax(1)
        sc = scores[np.arange(len(cls)), cls]
        order = np.argsort(-sc, kind="stable")
        q, cls, sc = order, cls[order], sc[order]
    else:
        flat = scores.reshape(-1)
        k = min(300, flat.size)
        order = np.argsort(-flat, kind="stable")[:k]
        q, cls, sc = order // nc, order % nc, flat[order]
    keep = sc > conf
    q, cls, sc = q[keep][:max_det], cls[keep][:max_det], sc[keep][:max_det]
    b = boxes[0][q].astype(np.float64)
    xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
    if variant in ("stretch", "stretch-bestclass"):
        H, W = shape
        xyxy *= np.array([W, H, W, H])
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, W)
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, H)
    else:
        xyxy = scale_boxes((size, size), torch.from_numpy(xyxy * size), shape).numpy()
    return [(xyxy[i].tolist(), float(sc[i]), int(cls[i])) for i in range(len(sc))]


FAMILIES = {"detr": detr, "yolox": yolox, "picodet": picodet, "yolov8": yolov8, "yolo26": yolo26}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=list(MODELS))
    p.add_argument("--variant", default="ref")
    p.add_argument("--list", required=True)
    p.add_argument("--image-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--conf", type=float, default=0.025)
    p.add_argument("--max-det", type=int, default=100)
    a = p.parse_args()
    repo, family, size = MODELS[a.model]
    path = model_path(repo)
    sess = session(path)
    fn = FAMILIES[family]
    rows = [line.split("\t") for line in Path(a.list).read_text().splitlines() if line.strip()]
    results = []
    t0 = time.time()
    for image_id, file_name, *_ in rows:
        for box, score, cls in fn(sess, str(Path(a.image_dir) / file_name), size, a.conf, a.max_det, a.variant):
            x1, y1, x2, y2 = box
            results.append({"image_id": int(image_id), "category_id": COCO80_TO_91[cls],
                            "bbox": [round(x1, 3), round(y1, 3), round(x2 - x1, 3), round(y2 - y1, 3)],
                            "score": round(score, 6)})
    Path(a.out).write_text(json.dumps(results))
    print(f"{a.model}/{a.variant}: {len(rows)} images, {len(results)} detections, {time.time() - t0:.1f} s, "
          f"model {path}")


if __name__ == "__main__":
    main()
