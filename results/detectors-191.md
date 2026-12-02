# Object detector presets: CPU latency and COCO subset AP (inference4j#191)

Run 2026-12-02. One model per JVM / Python process, sequential.

## Setup

- Machine: Apple M4 Pro (14 cores), 48 GB, macOS 26.2 (arm64).
- Java: OpenJDK 25.0.1 (HotSpot); inference4j-core 0.15.0 built from `main` (f61a46b) via `publishToMavenLocal`;
  ONNX Runtime Java 1.28.0, CPU EP.
- Python: 3.13.0, onnxruntime 1.24.1, opencv-python 4.13.0, Pillow 12.1.1, transformers 4.45.2, ultralytics 8.4.14,
  torch 2.10.0, pycocotools 2.0.11.
- ORT threads (both sides): intra-op 4, inter-op 1, sequential execution, all graph optimizations.
- Models: the `model.onnx` files inference4j resolves from `huggingface.co/inference4j/*` (the Python side reads the
  same files from the inference4j cache, `~/.cache/inference4j/hub` or `$INFERENCE4J_CACHE_DIR`).

### Latency

`detector.detect(BufferedImage)` with the preset's defaults (threshold, IoU, max 300 detections) and 4 ORT threads.
Includes preprocessing (resize, tensor conversion) and decoding/NMS; excludes JPEG decoding. 10 warm-up runs, then 100
timed runs cycling over the first 10 images of the subset (ids 139..1000, sizes 375–640 px). Median and p95
(nearest rank). Raw runs: `inference4j_<model>_inference4j.json` in this folder (format extended with
`median_seconds`, `p95_seconds`, OS and ORT jar version in `metadata`).

### Accuracy

- Subset: the first 500 image ids of COCO val2017 `instances_val2017.json`, sorted ascending (ids 139..56545, 3504
  non-crowd boxes). List: `coco191/val2017-subset-500.tsv` (id, file name, width, height).
- Both sides: score threshold 0.025, at most 100 detections per image, the same NMS IoU threshold (YOLOX 0.45 =
  demo default, PicoDet 0.6 = PaddleDetection config, YOLOv8 0.7 = Ultralytics default; inference4j gets it through
  `detect(image, 0.025f, iou)`). EXIF orientation ignored on both sides (COCO boxes are in stored-pixel order;
  ImageIO ignores it).
- AP@[.5:.95] and AP50 with pycocotools (`COCOeval`, bbox, `imgIds` = subset). COCO-80 index to COCO-91 id map
  checked by name against `Labels.coco()`.
- Python reference = the authors' pipeline on the same ONNX file (`python/coco191/ref_detect.py`):
  - D-FINE, RT-DETRv2: `transformers` `RTDetrImageProcessor` (Pillow bilinear 640 × 640 stretch, /255) and its
    `post_process_object_detection(use_focal_loss=True)`.
  - YOLOX: `preproc`, `demo_postprocess`, `multiclass_nms` (class-agnostic) copied verbatim from the YOLOX repo.
  - PP-PicoDet: PaddleDetection TestReader (RGB, cv2 bicubic 416 × 416 stretch, ImageNet mean/std), PicoHeadV2
    decode and MultiClassNMS (class-aware, top 1000 per class, keep 100) in numpy.
  - YOLOv8n: Ultralytics `LetterBox` + `non_max_suppression` (class-aware) + `scale_boxes`.
  - YOLO26n: Ultralytics `LetterBox` + the end-to-end head's `get_topk_index` (top-k over query × class pairs).
- AP on a 500-image subset is not the full-set AP and is not comparable with the authors' figures (different
  images, threshold 0.025, 100 detections). It detects drift between inference4j and the reference.

## Results

| Preset | Input | Median ms | p95 ms | AP i4j | AP50 i4j | AP Python ref | AP50 Python ref | Gap (AP) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `DetrDetector.dfineNano()` | 640x640 | 26.3 | 28.1 | 45.61 | 62.34 | 45.59 | 62.44 | +0.02 |
| `DetrDetector.dfineSmall()` | 640x640 | 50.4 | 52.5 | 51.36 | 67.69 | 51.43 | 67.82 | -0.07 |
| `DetrDetector.dfineMedium()` | 640x640 | 101.6 | 104.3 | 54.44 | 71.15 | 54.45 | 71.17 | -0.01 |
| `DetrDetector.dfineLarge()` | 640x640 | 164.6 | 175.2 | 57.31 | 74.05 | 57.49 | 74.25 | -0.18 |
| `DetrDetector.rtDetrV2()` | 640x640 | 106.2 | 129.8 | 50.63 | 67.17 | 50.62 | 67.21 | +0.01 |
| `YoloXDetector.nano()` | 416x416 | 9.8 | 11.3 | 26.82 | 41.64 | 26.82 | 41.78 | +0.00 |
| `YoloXDetector.tiny()` | 416x416 | 15.2 | 16.8 | 33.67 | 50.5 | 33.58 | 50.33 | +0.09 |
| `YoloXDetector.s()` | 640x640 | 39.7 | 43.3 | 41.85 | 59.8 | 41.93 | 59.86 | -0.08 |
| `PicoDetDetector.s()` | 416x416 | 14.9 | 16.3 | 36.12 | 51.27 | 36.11 | 51.24 | +0.01 |
| `PicoDetDetector.m()` | 416x416 | 21.7 | 22.9 | 41.08 | 56.9 | 41.09 | 56.87 | -0.01 |
| `Yolo26Detector.builder()` | 640x640 | 15.1 | 16.6 | 43.47 | 59.55 | 43.62 | 59.52 | -0.15 |
| `YoloV8Detector.builder()` | 640x640 | 20.1 | 23.8 | 39.01 | 53.9 | 39.21 | 54.07 | -0.20 |

Detections per run and the per-file AP: `coco191/ap.jsonl`; joined table: `coco191/detectors-191.json`.

## Gaps over 1 AP, with diagnostics

Diagnostic Python variants change one step at a time (same files, same thresholds):

| Model | Variant | AP | AP50 |
|---|---|---:|---:|
| YOLO26n | reference (letterbox, top-k pairs) | 43.62 | 59.52 |
| YOLO26n | stretch resize (Pillow bilinear, as the onnx-community `preprocessor_config.json`), top-k pairs | 40.40 | 55.34 |
| YOLO26n | stretch resize, best class per query (the inference4j algorithm) | 39.63 | 54.18 |
| YOLO26n | inference4j | 39.45 | 54.06 |
| YOLOv8n | reference (letterbox bilinear, class-aware NMS) | 39.21 | 54.07 |
| YOLOv8n | class-agnostic NMS (as inference4j) | 38.66 | 53.45 |
| YOLOv8n | class-agnostic NMS + nearest-neighbour letterbox resize | 38.24 | 52.75 |
| YOLOv8n | inference4j | 37.88 | 52.43 |

- **YOLO26n, -4.2 AP**: `Yolo26Detector` stretches the image to 640 × 640 (Java2D bilinear) instead of letterboxing
  it: -3.2 AP (verified). Taking each query's best class instead of the top query × class pairs: -0.8 AP (verified).
  The remaining -0.2 is the Java2D vs Pillow resize.
- **YOLOv8n, -1.3 AP**: class-agnostic NMS: -0.55 AP (verified). `DetectionOps.Letterbox.apply` draws with
  `Graphics2D.drawImage` and no interpolation hint, i.e. nearest neighbour: about -0.4 AP (verified with a cv2
  nearest-neighbour letterbox in Python). The last ~-0.4 is unattributed (Java2D vs cv2 nearest sampling, padding
  rounding `Math.round(pad)` vs `round(pad ± 0.1)`); unverified.

All other presets match the reference within 0.2 AP.

**Fixed in inference4j (2026-12-02):** `Yolo26Detector` now letterboxes and keeps the top (query, class) pairs;
`DetectionOps.Letterbox.apply` resizes bilinearly; `YoloV8Detector` runs NMS per class by default
(`.classAgnosticNms(true)` restores the old behavior). Re-measured: YOLO26n 43.47 AP (reference 43.62, gap -0.15),
YOLOv8n 39.01 AP (reference 39.21, gap -0.20). The tables above show the re-measured rows; the diagnosis rows below
them describe the code before the fix.

## Reproduce

```
# data (scratch, outside the repository): instances_val2017.json + the 500 images
cd python
python coco191/make_subset.py --coco-dir $COCO --out-list ../results/coco191/val2017-subset-500.tsv
LIST=$PWD/../results/coco191/val2017-subset-500.tsv
# Java, one preset per JVM; latency JSON goes to results/
cd ../java
./gradlew runDetectors --args="--preset dfine-small --mode both --coco-dir $COCO --list $LIST --dets-dir $DETS"
# Python reference and AP
cd ../python
python coco191/ref_detect.py --model dfine-small --list $LIST --image-dir $COCO/val2017 --out $DETS/dfine-small_python-ref.json
python coco191/evaluate.py --ann $COCO/instances_val2017.json --list $LIST $DETS/*.json > ../results/coco191/ap.jsonl
python coco191/summarize.py --java-results ../results --ap ../results/coco191/ap.jsonl \
  --out-md table.md --out-json ../results/coco191/detectors-191.json
```

Wall time: about 14 minutes for all 12 presets on both sides, plus 1 minute of diagnostics.
