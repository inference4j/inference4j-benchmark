# inference4j-benchmark

Latency and accuracy benchmarks for [inference4j](https://github.com/inference4j/inference4j), the Java library for
running ONNX models, measured against Python reference implementations.

The repository has two harnesses that write the same JSON format into one shared `results/` folder:

- `java/` runs the inference4j task wrappers (Gradle, Java 21+).
- `python/` runs each model twice: with `onnxruntime` on the same ONNX file inference4j runs, and the way Python
  users usually run it (PyTorch through `transformers`, `sentence-transformers`, `timm`, `silero-vad`, `gliner`,
  `kokoro`, or the model's own package). It also holds the reference pipelines used for the COCO accuracy check and
  the chart script.

Models covered: image classification, CLIP, object detection, pose estimation (RTMO), promptable segmentation
(SAM 2.1), text detection (CRAFT), OCR (PP-OCRv6), handwriting recognition (TrOCR), sentence embeddings, reranking, text classification, zero-shot
classification, prompt injection detection, named entities and PII (GLiNER), punctuation restoration, translation
(Marian), summarization (Flan-T5), text generation (GPT-2), speech recognition (Wav2Vec2, Moonshine), voice activity
detection (Silero), speech synthesis (Kitten TTS, Kokoro) and the English phonemizer. The `onnxruntime-genai`
models (Phi, Qwen, SmolLM) and depth estimation are not measured yet.

## Layout

```
fixtures/   input files shared by both harnesses (cat.jpg, text.jpg, skier.jpg, speech.wav, speech-16k.wav)
java/       Gradle project: per-model benchmarks, the object detector runner, a stage profiler
python/     Python harness: per-model benchmarks, compare.py, charts.py, coco191/ accuracy scripts
results/    every result file, tracked in git
  inference4j_<model>[-<variant>]_<framework>.json   one latency result per model (and input) and framework
  comparison.json                        per-model medians and p95 of the three runs (compare.py)
  charts/                                SVG charts, one per model family (charts.py)
  detectors-191.md                       object detector report (latency + COCO subset AP)
  coco191/                               subset image list, per-run AP (ap.jsonl), joined table (detectors-191.json)
  trocr-128.md                           handwriting recognition report (latency + IAM subset error rates)
  iam128/                                error rates and agreement with transformers (summary.json)
```

Result files are named after the inference4j model id and the framework that produced them, for example
`inference4j_resnet50-v1-7_inference4j.json` (Java), `inference4j_resnet50-v1-7_python-onnxruntime.json` (Python,
same ONNX file) and `inference4j_resnet50-v1-7_huggingface.json` (Python, original library), so both sides share one
flat folder and `python/compare.py` joins them on the model id. `fixtures/speech-16k.wav` is `speech.wav` downmixed to
mono and resampled to 16 kHz (SciPy `resample_poly`, 16-bit PCM), so neither side times a resampler. Models measured
on two inputs add the input to the name, for example `inference4j_kokoro-82m-v1.0-paragraph_inference4j.json`
(`variant` in the JSON). `fixtures/skier.jpg` is COCO val2017 image 000000000785
([Flickr](http://farm8.staticflickr.com/7015/6795644157_f019453ae7_z.jpg), CC BY 2.0).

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
`text-classify`, `rtmo`, `sam2`, `ocr`, `zero-shot`, `prompt-injection`, `gliner`, `gliner-pii`, `punctuation`,
`marian`, `flan-t5`, `gpt2`, `moonshine-tiny`, `moonshine-small`, `kitten-sentence`, `kitten-paragraph`,
`kokoro-sentence`, `kokoro-paragraph`, `phonemizer-sentence`, `phonemizer-paragraph`. Kokoro on the paragraph takes
about 8 s per call; the published run used `--runs 20` for it on every side. YOLOv8n and YOLO26n are measured by the object detector runner below, not by this suite.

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

Text line recognizers on handwriting (one preset per JVM; see `results/trocr-128.md` for the full procedure):

```
cd java
./gradlew runRecognizers --args="--preset trocr-small-handwritten --mode both --lines-dir $IAM --out-dir $IAM/java"
```

`--mode read` writes what the recognizer reads on every line to `--out-dir`; `--mode latency` writes the latency
JSON to `../results`. Presets: `trocr-small-handwritten`, `trocr-base-handwritten`, `trocr-small-printed`,
`trocr-base-printed`, `pp-ocrv6-small-rec`, `pp-ocrv6-tiny-rec`. They need a release that contains `TrOcrRecognizer`.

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
python benchmarks/bench_moonshine_ort.py --size small
python benchmarks/bench_kokoro.py --variant paragraph --runs 20
python compare.py                       # joins the three runs per model, writes ../results/comparison.json
python charts.py                        # writes ../results/charts/*.svg from the result files
```

The newer models need a second environment (`requirements-transformers5.txt`: transformers 5, misaki, kokoro,
gliner, punctuators, rtmlib), and the original Kitten TTS run (`bench_kitten.py`) a third one with `kittenml`;
`python/BENCHMARK_NOTES.md` lists which script runs where. `run_all.py` runs every script with one interpreter, so
run the scripts of the newer models one by one.

The `*_ort.py` scripts read the ONNX files from the inference4j model cache (`$INFERENCE4J_CACHE_DIR`, else
`~/.cache/inference4j`): run the Java benchmark first. `requirements.txt` pins `onnxruntime` to the version the
Java side uses (1.28.0). Per-model setup and differences: `python/BENCHMARK_NOTES.md`.

IAM handwriting scripts (`python/iam128/`): `make_subset.py` (writes the fixed 500-line sample of the IAM test
set as PNG files), `ref_trocr.py` (Hugging Face `transformers` on the original TrOCR checkpoints), `evaluate.py`
(character and word error rates, and how often inference4j reads the same text as `transformers`). The IAM lines
are written to a scratch folder you pass in; IAM is published for non-commercial research and is not part of the
repository.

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

Median / p95 in ms, single fixture input, 4 ONNX Runtime threads (4 PyTorch threads), 50 measured calls unless
noted. "Python ORT" runs the inference4j ONNX file with `onnxruntime` and the same pre- and postprocessing; "Python
original" runs the model's usual library. Bars show the median with a p95 whisker; setup and differences per model:
`python/BENCHMARK_NOTES.md`.

#### Vision

![Vision latency](results/charts/vision.svg)

| Model | Task | Input | inference4j | Python ORT | Python original | Original library |
|---|---|---|---:|---:|---:|---|
| ResNet-50 | image classification | cat.jpg, 224x224 | 11.4 / 11.6 | 12.1 / 12.2 | 14.6 / 14.9 | transformers (`microsoft/resnet-50`, v1.5) |
| EfficientNet-Lite4 | image classification | cat.jpg, 224x224 | 10.4 / 10.6 | 10.3 / 10.5 | 254 / 265 | timm `tf_efficientnet_lite4` at 224x224 |
| CLIP ViT-B/32 | zero-shot image classification | cat.jpg + 3 labels | 33.7 / 36.8 | 34.7 / 42.9 | 25.0 / 25.9 | transformers |
| RTMO-s | pose estimation | skier.jpg, 640x640 | 34.9 / 44.2 | 34.1 / 41.3 | 34.4 / 40.4 | rtmlib (onnxruntime, same ONNX file) |
| SAM 2.1 Hiera Tiny | segmentation, one point | cat.jpg, 1024x1024 | 483 / 519 | 500 / 531 | 392 / 406 | transformers |
| CRAFT MLT-25K | text detection | text.jpg, 1280x736 | 584 / 600 | 610 / 622 | - | none (see notes) |
| PP-OCRv6 tiny | OCR (detection + recognition) | text.jpg, one line | 23.6 / 25.1 | 19.8 / 20.2 | - | none (PaddleOCR not run) |

The chart also shows four object detectors from the detector run above (inference4j only, 100 calls over 10 COCO
images, Java 25).

#### Text

![Text latency](results/charts/text.svg)

| Model | Task | Input | inference4j | Python ORT | Python original | Original library |
|---|---|---|---:|---:|---:|---|
| all-MiniLM-L6-v2 | sentence embeddings | 10-word sentence | 1.03 / 1.13 | 0.93 / 1.02 | 2.65 / 2.72 | sentence-transformers |
| ms-marco-MiniLM-L-6-v2 | cross-encoder reranking | query + document | 1.09 / 1.20 | 1.08 / 1.19 | 2.74 / 2.85 | sentence-transformers |
| DistilBERT SST-2 | text classification | 8-word sentence | 2.46 / 2.59 | 2.58 / 2.93 | 6.30 / 6.60 | transformers |
| DeBERTa-v3-base zero-shot v2.0-c | zero-shot classification | 13 words + 3 labels | 19.0 / 20.3 | 18.6 / 19.3 | 72.8 / 74.5 | transformers |
| DeBERTa-v3-base prompt injection v2 | prompt injection detection | 9 words | 6.79 / 7.13 | 6.38 / 6.77 | 23.6 / 24.2 | transformers |
| GLiNER small v2.1 | named entities | 17 words + 3 labels | 5.69 / 6.13 | 5.67 / 6.25 | 16.6 / 17.5 | gliner |
| GLiNER PII base v1.0 | PII entities | 12 words + 3 labels | 9.60 / 13.8 | 9.28 / 10.5 | 20.1 / 21.4 | gliner |
| punctuation-fullstop-truecase-english | punctuation, true-casing | 23 lower-case words | 1.89 / 2.05 | 1.76 / 2.22 | 18.5 / 21.5 | punctuators (onnxruntime, same ONNX file) |

#### Text generation

![Text generation throughput](results/charts/generation.svg)

Greedy decoding with a KV cache; every side produces the same text. Tokens per second = generated tokens / median
call time, the whole call included (tokenization, encoder or prefill, decoding). The generative models get their own
chart because their latency depends on the output length; in tokens per second they compare across models.

| Model | Task | Input | Tokens | inference4j ms | Python ORT ms | Python original ms | Tokens/s (i4j / ORT / original) | Original library |
|---|---|---|---:|---:|---:|---:|---|---|
| opus-mt-en-de | translation | 15-word sentence | 14 | 33.7 / 39.6 | 33.2 / 39.2 | 54.7 / 59.2 | 415 / 422 / 256 | transformers |
| Flan-T5 small | summarization | 51-word paragraph | 16 | 31.9 / 35.1 | 28.3 / 29.4 | 58.1 / 59.6 | 501 / 565 / 276 | transformers |
| GPT-2 | text generation | 6-token prompt | 32 | 152 / 168 | 150 / 182 | 185 / 195 | 211 / 214 / 173 | transformers |

#### Speech recognition

![Speech recognition latency](results/charts/speech-recognition.svg)

| Model | Task | Input | inference4j | Python ORT | Python original | Original library |
|---|---|---|---:|---:|---:|---|
| Wav2Vec2 Base 960h | speech recognition | 11 s, 16 kHz | 264 / 273 | 266 / 296 | 114 / 119 | transformers |
| Moonshine streaming tiny | speech recognition | 11 s, 16 kHz | 112 / 118 | 114 / 144 | 88.9 / 91.4 | transformers (float32 weights) |
| Moonshine streaming small | speech recognition | 11 s, 16 kHz | 223 / 240 | 217 / 258 | 192 / 197 | transformers (float32 weights) |
| Silero VAD | voice activity detection | 11 s, 16 kHz | 21.6 / 22.3 | 19.6 / 20.3 | 22.7 / 23.4 | silero-vad (torch.hub) |

#### Text to speech

![Text to speech real-time factor](results/charts/text-to-speech.svg)

Default voice and speed. Real-time factor = median call time / length of the audio produced (lower is faster); the
call includes phonemization. Sentence: 9 words; paragraph: 51 words, one chunk on every side.

| Model | Input | Audio | inference4j ms | Python ORT ms | Python original ms | RTF (i4j / ORT / original) | Original library |
|---|---|---:|---:|---:|---:|---|---|
| Kitten TTS 2 nano | sentence | 3.6 s | 133 / 134 | 123 / 125 | 117 / 118 | 0.037 / 0.035 / 0.033 | kittenml (onnxruntime 1.32) |
| Kitten TTS 2 nano | paragraph | 16.6 s | 454 / 461 | 454 / 456 | 428 / 430 | 0.027 / 0.027 / 0.026 | kittenml (onnxruntime 1.32) |
| Kokoro 82M v1.0 | sentence | 3.3 s | 1468 / 1668 | 1371 / 1529 | 246 / 247 | 0.45 / 0.42 / 0.076 | kokoro (PyTorch, float32) |
| Kokoro 82M v1.0 | paragraph (20 calls) | 19.0 s | 7821 / 8308 | 6904 / 7537 | 1253 / 1269 | 0.41 / 0.36 / 0.066 | kokoro (PyTorch, float32) |
| EnglishPhonemizer | sentence | - | 0.04 / 0.06 | - | 0.94 / 3.13 | - | misaki |
| EnglishPhonemizer | paragraph | - | 0.23 / 0.34 | - | 1.95 / 1.99 | - | misaki |

#### Findings

On the same ONNX file with the same threads, inference4j is within 10% of Python `onnxruntime` on every model except
three: PP-OCRv6 tiny (19% slower, 23.6 vs 19.8 ms), Flan-T5 small (13%, 31.9 vs 28.3 ms) and Kokoro on the paragraph
(13%, 7.8 vs 6.9 s; 7% on the sentence, with a large run-to-run spread). These gaps sit in inference4j's own pre- and
postprocessing or decoding loop and have not been profiled yet. Silero VAD and all-MiniLM-L6-v2 are 10% slower:
Silero VAD makes 344 model calls per run, and calling the ONNX Runtime Java API directly costs the same per call as
inference4j, so that difference is the Java binding's per-call overhead (about 6 us more than the Python binding),
not inference4j's code.

Against the original Python libraries, inference4j is 2 to 10x faster on the encoder models (zero-shot, prompt
injection, GLiNER, punctuation, the MiniLM models, DistilBERT), where those libraries add per-call overhead around
the same small graph, and 1.2 to 1.8x faster on translation, summarization and GPT-2. The `EnglishPhonemizer` takes
0.04 to 0.23 ms against misaki's 0.9 to 2 ms (misaki runs a spaCy pipeline on every call), with the same phonemes.
Where the original library is faster, the graph or the weights differ: PyTorch runs Wav2Vec2 about 2.3x and SAM 2.1
about 1.2x faster than ONNX Runtime on this CPU; Moonshine and Kokoro run float32 PyTorch weights there, while the
inference4j files are 8-bit quantized (Kokoro's int8 graph is about 5.5x slower in ONNX Runtime than the float32
model in PyTorch, for inference4j and Python alike); and the `transformers` CLIP pipeline encodes the three labels
as one batch padded to the longest label, while the `text_model.onnx` export takes one label of 77 tokens per call
(the text encoder is about 24 of inference4j's 34 ms).

These results replace the February 2026 per-model run (Java 17, default thread settings, Python mostly on PyTorch,
hardware not recorded; inference4j 0.5.0 had been released the day before). It showed inference4j slower on CLIP
(96.6 vs 30.1 ms), ResNet-50 (31.9 vs 16.5 ms) and Wav2Vec2 (325.5 vs 103.0 ms). Running inference4j 0.6.0 on the
machine below reproduces those figures (29.1, 101.7 and 336.4 ms). The same 0.6.0 code with ONNX Runtime 1.28.0
instead of 1.23.0 takes 17.3, 49.4 and 196.8 ms, and 11.8, 34.0 and 267.5 ms with 4 intra-op threads instead of
the library default of one per logical core (14 here, including 4 efficiency cores). So the February gap came from
the older ONNX Runtime, from the 14-thread default, which slows ResNet-50 and CLIP by about 30% (it speeds up
Wav2Vec2), and for CLIP and Wav2Vec2 from the graph differences above. WAV decoding and resampling, timed in
February for the audio models, cost about 1.3 ms of the Wav2Vec2 call.

Charts: `python/charts.py` draws one chart per model family and the detector chart from the result JSON files
(including `results/coco191/detectors-191.json`); rerun it after new results. Bars show the median with a p95
whisker, on a log scale where the values span decades; the detector chart marks weights licensed Apache-2.0
(circles) and AGPL-3.0 (triangles).

## Machine

The numbers above come from a single developer laptop, not a dedicated benchmark host, with CPU execution only:
Apple M4 Pro (14 cores: 10 performance, 4 efficiency), 48 GB RAM, macOS 26.2 (arm64). The per-model run used Java 21
(GraalVM CE 21.0.2), inference4j 0.15.0 built from source, ONNX Runtime 1.28.0 on both sides, Python 3.13.0,
PyTorch 2.10.0, transformers 4.45.2, sentence-transformers 5.2.3 and timm 1.0.24; the newer models' second
environment adds transformers 5.25.1, gliner 0.2.24, punctuators 0.0.7, rtmlib 0.0.16, misaki 0.9.4 and kokoro 0.9.4
(same Python, PyTorch and onnxruntime), and the `kittenml` 0.9.9 run used Python 3.12, PyTorch 2.15.0 and the
onnxruntime 1.32.0 it installs. The December detector run
records Java 25.0.1, ONNX Runtime Java 1.28.0, Python 3.13.0 and onnxruntime 1.24.1. Versions and hardware are in
each JSON's `metadata`. Laptop results vary with thermal state and background load; treat them as relative
comparisons, not absolute figures for servers.

## License

Apache License 2.0, see [LICENSE](LICENSE). Models are downloaded at run time and keep their own licenses.
