# inference4j-benchmark

Latency and accuracy benchmarks for [inference4j](https://github.com/inference4j/inference4j), the Java library for
running ONNX models, measured against Python reference implementations.

The repository has two harnesses that write the same JSON format into one shared `results/` folder:

- `java/` runs the inference4j task wrappers (Gradle, Java 21+).
- `python/` runs each model twice: with `onnxruntime` on the same ONNX file inference4j runs, and the way Python
  users usually run it (PyTorch through `transformers`, `sentence-transformers`, `timm`, `silero-vad`). It also
  holds the reference pipelines used for the COCO accuracy check and the chart script.

## Layout

```
fixtures/   input files shared by both harnesses (cat.jpg, text.jpg, speech.wav, speech-16k.wav)
java/       Gradle project: per-model benchmarks, the object detector runner, a stage profiler
python/     Python harness: per-model benchmarks, compare.py, charts.py, coco191/ accuracy scripts
results/    every result file, tracked in git
  inference4j_<model>_<framework>.json   one latency result per model and framework
  comparison.json                        per-model medians and p95 of the three runs (compare.py)
  charts/                                SVG charts (charts.py)
  detectors-191.md                       object detector report (latency + COCO subset AP)
  coco191/                               subset image list, per-run AP (ap.jsonl), joined table (detectors-191.json)
```

Result files are named after the inference4j model id and the framework that produced them, for example
`inference4j_resnet50-v1-7_inference4j.json` (Java), `inference4j_resnet50-v1-7_python-onnxruntime.json` (Python,
same ONNX file) and `inference4j_resnet50-v1-7_huggingface.json` (Python, original library), so both sides share one
flat folder and `python/compare.py` joins them on the model id. `fixtures/speech-16k.wav` is `speech.wav` downmixed to
mono and resampled to 16 kHz (SciPy `resample_poly`, 16-bit PCM), so neither side times a resampler.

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

Per-model latency (writes `../results/inference4j_<model>_inference4j.json`; the published results ran one JVM
per benchmark):

```
cd java
./gradlew run                                          # all benchmarks, one after the other
./gradlew run --args="--benchmark resnet --warmup 5 --warmup-seconds 2 --runs 50"
```

Benchmarks: `resnet`, `efficientnet`, `craft`, `clip`, `wav2vec2`, `silero`, `sentence-embed`, `reranker`,
`text-classify`. YOLOv8n and YOLO26n are measured by the object detector runner below, not by this suite.

Stage profile (prints only): splits a call into preprocessing, `session.run` and postprocessing, compares the
library's default thread settings with 4 / 1, and times the path-based audio API:

```
./gradlew runProfile --args="resnet clip wav2vec2 silero"
```

Object detectors (one preset per JVM; see `results/detectors-191.md` for the full procedure):

```
cd java
./gradlew runDetectors --args="--preset dfine-small --mode both --coco-dir $COCO \
  --list ../results/coco191/val2017-subset-500.tsv --dets-dir $DETS"
```

`--mode latency` writes the latency JSON to `../results`; `--mode coco` writes COCO-format detections to `--dets-dir`.

## Running the Python side

Requirements: Python 3.11+ in a virtual environment outside or ignored by the repository.

```
cd python
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_all.py                       # every benchmarks/bench_*.py, one process each, results to ../results
python run_all.py --skip craft_ort
python benchmarks/bench_resnet_ort.py   # onnxruntime on the inference4j ONNX file
python benchmarks/bench_resnet.py       # original library
python compare.py                       # joins the three runs per model, writes ../results/comparison.json
python charts.py                        # writes ../results/charts/*.svg from the result files
```

The `*_ort.py` scripts read the ONNX files from the inference4j model cache (`$INFERENCE4J_CACHE_DIR`, else
`~/.cache/inference4j`): run the Java benchmark first. `requirements.txt` pins `onnxruntime` to the version the
Java side uses (1.28.0). Per-model setup and differences: `python/BENCHMARK_NOTES.md`.

COCO accuracy scripts (`python/coco191/`): `make_subset.py` (downloads the fixed 500-image subset),
`ref_detect.py` (authors' pre- and post-processing on the same ONNX files inference4j runs), `evaluate.py`
(pycocotools AP), `summarize.py` (joins latency and AP). COCO images and annotations are downloaded to a scratch
folder you pass in; they are not part of the repository.

## Methodology

- **Timed region**: one call from a decoded input to the task's result, the same on every side. Preprocessing
  (resize, normalization, tokenization, tensor conversion), inference and postprocessing (softmax, pooling, CTC
  decoding, NMS, box decoding, segment extraction) are included. Image and WAV decoding are excluded; audio
  benchmarks start from 16 kHz mono samples. Model load time is recorded separately as `load_seconds`.
- **Three runs per model**: inference4j; Python `onnxruntime` on the same ONNX file with the same pre- and
  postprocessing (framework `python-onnxruntime`); the model's usual Python library (framework named after it). The
  first two run the same graph on the same ONNX Runtime version, so their difference is the cost of the Java side.
- **Warm-up and runs**: at least 5 warm-up calls and at least 2 s of warm-up, then 50 measured calls (per-model
  suite, both sides). The time floor lets the JIT compile the Java tokenizers and preprocessing on millisecond-scale
  models. Each result records the warm-up count it used (`warmup_runs`) and `measured_runs`. The detector runs used
  10 warm-up and 100 measured calls cycling over 10 COCO images.
- **Statistics**: median and p95 (nearest rank), plus mean, trimmed mean, standard deviation, min and max.
- **Threads**: ONNX Runtime 4 intra-op and 1 inter-op thread on both sides, PyTorch `set_num_threads(4)` and
  `set_num_interop_threads(1)`. Recorded in each result's `metadata`.
- **Process isolation**: one model at a time, one JVM or Python process per model and framework.
- **Recorded environment**: every result's `metadata` has CPU model, core counts, RAM, OS, Java or Python version
  and the runtime and library versions.
- **CPU only** on both sides.
- **Accuracy (detectors)**: AP@[.5:.95] and AP50 with pycocotools on the first 500 image ids of COCO val2017
  (score threshold 0.025, at most 100 detections, the same NMS IoU on both sides). This subset AP is not the full-set
  AP and is not comparable with the model authors' figures; it detects drift between inference4j and the reference
  pipeline running the same ONNX file.

## Results

### Object detectors (2026-12-02)

CPU latency of `detect(BufferedImage)` with preset defaults, and AP on the 500-image COCO val2017 subset, inference4j
vs the authors' pipeline in Python on the same ONNX file. Full setup and diagnostics: `results/detectors-191.md`.

![Object detectors: COCO subset AP vs median latency](results/charts/detectors-ap-latency.svg)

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

### Per-model latency (2026-12-02)

![Per-model latency](results/charts/latency-per-model.svg)

Median / p95 in ms over 50 calls, single fixture input, 4 ONNX Runtime threads (4 PyTorch threads). "Python ORT" runs
the inference4j ONNX file with `onnxruntime`; "Python original" runs the model's usual library.

| Model | Task | Input | inference4j | Python ORT | Python original | Original library |
|---|---|---|---:|---:|---:|---|
| all-MiniLM-L6-v2 | sentence embeddings | 10-word sentence | 1.03 / 1.13 | 0.93 / 1.02 | 2.65 / 2.72 | sentence-transformers |
| ms-marco-MiniLM-L-6-v2 | cross-encoder reranking | query + document | 1.09 / 1.20 | 1.08 / 1.19 | 2.74 / 2.85 | sentence-transformers |
| DistilBERT SST-2 | text classification | 8-word sentence | 2.46 / 2.59 | 2.58 / 2.93 | 6.30 / 6.60 | transformers |
| Silero VAD | voice activity detection | 11 s, 16 kHz | 21.6 / 22.3 | 19.6 / 20.3 | 22.7 / 23.4 | silero-vad (torch.hub) |
| EfficientNet-Lite4 | image classification | cat.jpg, 224x224 | 10.4 / 10.6 | 10.3 / 10.5 | 254 / 265 | timm `tf_efficientnet_lite4` at 224x224 |
| ResNet-50 | image classification | cat.jpg, 224x224 | 11.4 / 11.6 | 12.1 / 12.2 | 14.6 / 14.9 | transformers (`microsoft/resnet-50`, v1.5) |
| CLIP ViT-B/32 | zero-shot image classification | cat.jpg + 3 labels | 33.7 / 36.8 | 34.7 / 42.9 | 25.0 / 25.9 | transformers |
| Wav2Vec2 Base 960h | speech recognition | 11 s, 16 kHz | 264 / 273 | 266 / 296 | 114 / 119 | transformers |
| CRAFT MLT-25K | text detection | text.jpg, 1280x736 | 584 / 600 | 610 / 622 | - | none (see notes) |

On the same ONNX file with the same threads, inference4j is within 10% of Python `onnxruntime` on every model and
faster on five of them. The largest gaps are Silero VAD and all-MiniLM-L6-v2 (10%). Silero VAD makes 344 model calls
per run, and calling the ONNX Runtime Java API directly costs the same per call as inference4j, so that difference
is the Java binding's per-call overhead (about 6 us more than the Python binding), not inference4j's code. Where the
original Python library is faster, the graph differs: the `transformers` CLIP pipeline encodes the three labels as
one batch padded to the longest label, while the `text_model.onnx` export takes one label of 77 tokens per call (the
text encoder is about 24 of inference4j's 34 ms); and PyTorch runs Wav2Vec2 about 2.3x faster than ONNX Runtime
does on this CPU, for inference4j and Python alike.

These results replace the February 2026 per-model run (Java 17, default thread settings, Python mostly on PyTorch,
hardware not recorded; inference4j 0.5.0 had been released the day before). It showed inference4j slower on CLIP
(96.6 vs 30.1 ms), ResNet-50 (31.9 vs 16.5 ms) and Wav2Vec2 (325.5 vs 103.0 ms). Running inference4j 0.6.0 on the
machine below reproduces those figures (29.1, 101.7 and 336.4 ms). The same 0.6.0 code with ONNX Runtime 1.28.0
instead of 1.23.0 takes 17.3, 49.4 and 196.8 ms, and 11.8, 34.0 and 267.5 ms with 4 intra-op threads instead of
the library default of one per logical core (14 here, including 4 efficiency cores). So the February gap came from
the older ONNX Runtime, from the 14-thread default, which slows ResNet-50 and CLIP by about 30% (it speeds up
Wav2Vec2), and for CLIP and Wav2Vec2 from the graph differences above. WAV decoding and resampling, timed in
February for the audio models, cost about 1.3 ms of the Wav2Vec2 call.

Charts: `python/charts.py` draws both charts from the result JSON files (including
`results/coco191/detectors-191.json`); rerun it after new results. Bars show the median with a p95 whisker on a log
scale; the detector chart marks weights licensed Apache-2.0 (circles) and AGPL-3.0 (triangles).

## Machine

The numbers above come from a single developer laptop, not a dedicated benchmark host, with CPU execution only:
Apple M4 Pro (14 cores: 10 performance, 4 efficiency), 48 GB RAM, macOS 26.2 (arm64). The per-model run used Java 21
(GraalVM CE 21.0.2), inference4j 0.15.0 built from source, ONNX Runtime 1.28.0 on both sides, Python 3.13.0,
PyTorch 2.10.0, transformers 4.45.2, sentence-transformers 5.2.3 and timm 1.0.24. The December detector run
records Java 25.0.1, ONNX Runtime Java 1.28.0, Python 3.13.0 and onnxruntime 1.24.1. Versions and hardware are in
each JSON's `metadata`. Laptop results vary with thermal state and background load; treat them as relative
comparisons, not absolute figures for servers.

## License

Apache License 2.0, see [LICENSE](LICENSE). Models are downloaded at run time and keep their own licenses.
