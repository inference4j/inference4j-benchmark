# inference4j-benchmark

Latency and accuracy benchmarks for [inference4j](https://github.com/inference4j/inference4j), the Java library for
running ONNX models, measured against Python reference implementations.

The repository has two harnesses that write the same JSON format into one shared `results/` folder:

- `java/` runs the inference4j task wrappers (Gradle, Java 21+).
- `python/` runs the same models the way Python users usually run them (PyTorch, `transformers`,
  `sentence-transformers`, `ultralytics`, `timm`, `onnxruntime`), plus the reference pipelines used for the COCO
  accuracy check.

## Layout

```
fixtures/   input files shared by both harnesses (cat.jpg, text.jpg, speech.wav)
java/       Gradle project: per-model benchmarks and the object detector runner
python/     Python harness: per-model benchmarks, compare.py, coco191/ accuracy scripts
results/    every result file, tracked in git
  inference4j_<model>_<framework>.json   one latency result per model and framework
  detectors-191.md                       object detector report (latency + COCO subset AP)
  coco191/                               subset image list, per-run AP (ap.jsonl), joined table (detectors-191.json)
```

Result files are named after the inference4j model id and the framework that produced them, for example
`inference4j_resnet50-v1-7_inference4j.json` (Java) and `inference4j_resnet50-v1-7_huggingface.json` (Python), so both
sides share one flat folder and `python/compare.py` joins them on the model id.

## Running the Java side

Requirements: a JDK 21 or newer (Gradle provisions the toolchain), network access to download models from
Hugging Face on first use (cached in `~/.cache/inference4j`, or `$INFERENCE4J_CACHE_DIR`).

The build resolves `io.github.inference4j:inference4j-core` from **mavenLocal first**, then Maven Central. To
benchmark unreleased changes, publish the library locally first:

```
# in a checkout of inference4j
./gradlew publishToMavenLocal -x test
```

The version is set in `java/gradle.properties` (`inference4jVersion=0.15.0`). To benchmark a published release from
Maven Central instead, skip mavenLocal and pick the version:

```
./gradlew run -PmavenCentralOnly -Pinference4jVersion=<released version>
```

The object detector presets in `DetectorPreset` need a release that contains them (0.15.0 or later).

Per-model latency (writes `../results/inference4j_<model>_inference4j.json`):

```
cd java
./gradlew run                                          # all benchmarks
./gradlew run --args="--benchmark resnet --warmup 2 --runs 5"
```

Benchmarks: `resnet`, `efficientnet`, `yolov8`, `yolo26`, `craft`, `clip`, `wav2vec2`, `silero`, `sentence-embed`,
`reranker`, `text-classify`.

Object detectors (one preset per JVM; see `results/detectors-191.md` for the full procedure):

```
cd java
./gradlew runDetectors --args="--preset dfine-small --mode both --coco-dir $COCO \
  --list ../results/coco191/val2017-subset-500.tsv --dets-dir $DETS"
```

`--mode latency` writes the latency JSON to `../results`; `--mode coco` writes COCO-format detections to `--dets-dir`.

Note: `yolov8` and `yolo26` in `./gradlew run` and the `yolov8n` / `yolo26n` detector presets write to the same file
name. The files in `results/` currently come from the detector runner.

## Running the Python side

Requirements: Python 3.11+ in a virtual environment outside or ignored by the repository.

```
cd python
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_all.py                       # every benchmarks/bench_*.py, results to ../results
python run_all.py --warmup 2 --runs 5 --skip craft
python benchmarks/bench_resnet.py       # a single benchmark
python compare.py                       # joins Java and Python results, writes comparison.json + chart
```

`bench_yolov8.py` downloads `yolov8n.pt` through Ultralytics into the working directory (ignored by git).

COCO accuracy scripts (`python/coco191/`): `make_subset.py` (downloads the fixed 500-image subset),
`ref_detect.py` (authors' pre- and post-processing on the same ONNX files inference4j runs), `evaluate.py`
(pycocotools AP), `summarize.py` (joins latency and AP). COCO images and annotations are downloaded to a scratch
folder you pass in; they are not part of the repository.

## Methodology

- **Timed region**: one call of the public API (`classify`, `detect`, `encode`, ...) on a decoded input. Preprocessing
  (resize, normalization, tokenization, tensor conversion) and postprocessing (softmax, decoding, NMS) are included.
  Image file decoding is excluded. Model load time is recorded separately as `load_seconds`.
- **Warm-up and runs**: each result records `warmup_runs` and `measured_runs`. The per-model suite used 1 warm-up and
  10 measured runs; the detector runs used 10 warm-up and 100 measured runs cycling over 10 COCO images.
- **Statistics**: mean, trimmed mean (min and max dropped), standard deviation, min, max; detector results also have
  median and p95 (nearest rank).
- **Threads**: the detector runs pin ONNX Runtime to 4 intra-op threads and 1 inter-op thread on both sides. The
  per-model suite uses each framework's default thread settings (ONNX Runtime and PyTorch both use all cores).
- **Process isolation**: one model at a time; the detector runs use one JVM / Python process per preset.
- **CPU only** on both sides.
- **Accuracy (detectors)**: AP@[.5:.95] and AP50 with pycocotools on the first 500 image ids of COCO val2017
  (score threshold 0.025, at most 100 detections, the same NMS IoU on both sides). This subset AP is not the full-set
  AP and is not comparable with the model authors' figures; it detects drift between inference4j and the reference
  pipeline running the same ONNX file.
- **What the per-model comparison measures**: for most models the Python side runs the PyTorch checkpoint through its
  usual library, not the ONNX file inference4j runs, so it compares developer experience, not identical graphs.
  CRAFT is the exception (ONNX Runtime on both sides). See `python/BENCHMARK_NOTES.md`.

## Results

### Object detectors (2026-12-02)

CPU latency of `detect(BufferedImage)` with preset defaults, and AP on the 500-image COCO val2017 subset, inference4j
vs the authors' pipeline in Python on the same ONNX file. Full setup and diagnostics: `results/detectors-191.md`.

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

Every preset matches its reference within 0.2 AP. YOLO26n and YOLOv8n were 4.2 and 1.3 AP behind before
inference4j fixed their preprocessing and NMS; `results/detectors-191.md` keeps the step-by-step diagnosis.

### Per-model latency (2026-02-19)

Mean of 10 runs after 1 warm-up, default thread settings, single fixture input. Older run with an earlier inference4j
version (Java 17); rerun before quoting.

| Model | Task | Input | inference4j (Java) mean ms | Python framework | Python mean ms |
|---|---|---|---:|---|---:|
| all-MiniLM-L6-v2 | sentence embeddings | 10-word sentence | 1.6 | sentence-transformers | 3.7 |
| ms-marco-MiniLM-L-6-v2 | cross-encoder reranking | query + document | 2.0 | sentence-transformers | 3.8 |
| DistilBERT SST-2 | text classification | 8-word sentence | 3.6 | transformers | 7.8 |
| Silero VAD | voice activity detection | speech.wav | 24.9 | silero (torch.hub) | 25.0 |
| ResNet-50 | image classification | cat.jpg, 224x224 | 31.9 | transformers (microsoft/resnet-50) | 16.5 |
| EfficientNet-Lite4 | image classification | cat.jpg | 38.3 (Lite4, 280x280) | timm (Lite0, 224x224) | 256.3 |
| CLIP ViT-B/32 | zero-shot image classification | cat.jpg + 3 labels | 96.6 | transformers | 30.1 |
| Wav2Vec2 Base 960h | speech recognition | speech.wav | 325.5 | transformers | 103.0 |
| CRAFT MLT-25K | text detection | text.jpg | 784.8 | onnxruntime (same ONNX) | 953.0 |

Not directly comparable, so left out of the table: EfficientNet differs in model size (Lite4 vs Lite0 in `timm`),
and the Python YOLO results (`inference4j_yolov8n_ultralytics.json`, `inference4j_yolo26n_huggingface.json`, the latter
an RT-DETR proxy) are single-image runs from February, while the Java YOLO files now hold the December detector runs
above.

## Machine

The numbers above come from a single developer laptop, not a dedicated benchmark host, with CPU execution only. The
December detector run used an Apple M4 Pro (14 cores), 48 GB RAM, macOS 26.2 (arm64), and records Java 25.0.1, ONNX Runtime Java 1.28.0, Python 3.13.0 and
onnxruntime 1.24.1 (versions in each JSON's `metadata`). The February per-model run records only Java 17 and Python
3.13 / torch 2.10; it was taken on Apple Silicon but its hardware is not recorded in the files. Laptop results vary
with thermal state and background load; treat them as relative comparisons, not absolute figures for servers.

## License

Apache License 2.0, see [LICENSE](LICENSE). Models are downloaded at run time and keep their own licenses.
