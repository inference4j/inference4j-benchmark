# Python benchmark notes

## Three runs per model

Each per-model benchmark has up to three results, one process each:

| Result file suffix | Script | What runs |
|---|---|---|
| `_inference4j.json` | `java/` (`./gradlew run`) | the inference4j task wrapper on the ONNX file from the inference4j Hugging Face repo |
| `_python-onnxruntime.json` | `benchmarks/bench_<model>_ort.py` | `onnxruntime` on the same ONNX file, with the same pre- and postprocessing |
| `_<library>.json` | `benchmarks/bench_<model>.py` | the model's usual Python library, usually PyTorch |

The `python-onnxruntime` run isolates the cost of the Java side (JNI, Java preprocessing, tensor copies): the graph,
the runtime version and the thread settings are the same. The original-library run answers a different question,
how inference4j compares with the way Python users usually run the model; the graphs differ (PyTorch kernels,
sometimes a different checkpoint or padding strategy).

The `_ort.py` scripts read the ONNX files from the inference4j model cache (`INFERENCE4J_CACHE_DIR`, else
`~/.cache/inference4j`), so run the Java benchmark first.

## Environments

The scripts need two Python environments, both with `onnxruntime==1.28.0` (the version the Java side uses):

| Environment | Requirements | Scripts |
|---|---|---|
| main | `requirements.txt` (transformers 4.45.2, PyTorch 2.10.0) | every `_ort.py` script except the three listed below; the original-library runs of the first nine models, zero-shot, prompt injection, Flan-T5 and GPT-2 |
| transformers 5 | `requirements-transformers5.txt` (transformers 5.25.1, PyTorch 2.10.0, misaki, kokoro, gliner, punctuators, rtmlib) | `bench_sam2.py`, `bench_moonshine.py`, `bench_marian.py` (needs sentencepiece), `bench_gliner.py`, `bench_gliner_pii.py`, `bench_punctuation.py`, `bench_rtmo.py`, `bench_ocr_ort.py` (pyclipper), `bench_kitten_ort.py`, `bench_kokoro_ort.py`, `bench_kokoro.py`, `bench_phonemizer.py` |

`bench_kitten.py` runs the original `kittenml` library, whose English front end needs spaCy's `en_core_web_sm` (not
on PyPI) and many other packages; it ran in a separate environment with Python 3.12, kittenml 0.9.9 and the
onnxruntime 1.32.0 that kittenml installs, recorded in its result's `metadata`. Because the scripts are split over
environments, `run_all.py` (one interpreter for every script) only suits the first nine models; run the others one by
one with the right interpreter. `bench_moonshine*.py` take `--size tiny|small`, the speech synthesis and phonemizer
scripts take `--variant sentence|paragraph`.

## Model matrix

| Benchmark | Original library | Same ONNX file in Python ORT | Notes |
|---|---|---|---|
| all-MiniLM-L6-v2 | `sentence-transformers` | yes | |
| ms-marco-MiniLM-L-6-v2 | `sentence-transformers` (`CrossEncoder`) | yes | |
| DistilBERT SST-2 | `transformers` pipeline | yes | |
| Silero VAD | `silero-vad` via `torch.hub` (PyTorch JIT) | yes | the library has its own segmentation rules |
| EfficientNet-Lite4 | `timm` (`tf_efficientnet_lite4`) | yes | timm run at 224x224, the ONNX file's input size (timm's default is 380x380) |
| ResNet-50 | `transformers` pipeline (`microsoft/resnet-50`) | yes | different checkpoint: ResNet v1.5 in PyTorch, v1 in the ONNX file |
| CLIP ViT-B/32 | `transformers` pipeline | yes | see below |
| Wav2Vec2 Base 960h | `transformers` pipeline | yes | |
| CRAFT MLT-25K | none | yes | the `craft-text-detector` package does not work with current torchvision; the ORT script reimplements the reference pre- and postprocessing |
| RTMO-s | `rtmlib` 0.0.16 (onnxruntime) | yes | MMPose needs mmcv built from source; see below |
| SAM 2.1 Hiera Tiny | `transformers` `Sam2Model` | yes | |
| PP-OCRv6 tiny (det + rec) | none | yes | PaddleOCR with paddlepaddle is too heavy for this suite |
| DeBERTa-v3-base zero-shot v2.0-c | `transformers` zero-shot pipeline | yes | |
| DeBERTa-v3-base prompt injection v2 | `transformers` text-classification pipeline | yes | |
| GLiNER small v2.1, GLiNER PII base v1.0 | `gliner` 0.2.24 (PyTorch) | yes | |
| punctuation-fullstop-truecase-english | `punctuators` 0.0.7 (onnxruntime) | yes | the library runs the same ONNX file |
| opus-mt-en-de | `transformers` `MarianMTModel.generate` | yes | greedy |
| Flan-T5 small | `transformers` `generate` | yes | greedy |
| GPT-2 | `transformers` `generate` | yes | greedy, 32 new tokens |
| Moonshine streaming tiny / small | `transformers` `MoonshineStreamingForConditionalGeneration` | yes | different weights: 8-bit `.ort` graphs vs float32 PyTorch |
| TrOCR small / base, handwritten / printed | `transformers` `VisionEncoderDecoderModel.generate` | no | greedy, 64 new tokens; accuracy on IAM lines rather than the three-run latency comparison: `iam128/`, `results/trocr-128.md` |
| Kitten TTS 2 nano | `kittenml` 0.9.9 (onnxruntime 1.32.0) | yes | see below |
| Kokoro 82M v1.0 | `kokoro` 0.9.4 (PyTorch) | yes | different weights: int8 ONNX vs float32 PyTorch |
| EnglishPhonemizer | `misaki` 0.9.4 | no | lexicon and rule code; its ONNX fallback does not run on these inputs |

Object detectors are not part of this suite: `java/.../detection/DetectorBenchmarkRunner.java` and `coco191/`
measure them, see `../results/detectors-191.md`. The genai models (Phi-3, Phi-3.5 Vision, Phi-4, Qwen3, Qwen3-VL,
SmolLM3) are not measured yet; see the last section.

## Inputs

Fixed inputs live in `benchmarks/inputs.py` and `java/.../benchmarks/Inputs.java`. Images: `cat.jpg` (SAM 2, one
foreground click at (160, 160)), `text.jpg` (OCR), `skier.jpg` (RTMO; COCO val2017 image 000000000785, CC BY 2.0).
Audio: `speech-16k.wav` (11 s). Text: one short sentence or paragraph per model. Generative models decode greedily
and record the generated token count (`output_metrics.generated_tokens`); speech synthesis records the audio length
(`output_metrics.audio_seconds`). Speech synthesis and the phonemizer run twice, on a 9-word sentence and a 51-word
paragraph (`variant` in the result and its file name).

## Timed span

The same on all three runs: one call from a decoded input to the task's result. Included: preprocessing (resize,
normalization, tokenization, tensor conversion), inference, postprocessing (softmax, pooling, CTC decoding, box
decoding, segment extraction). Excluded: image and WAV decoding, model loading (recorded as `load_seconds`).
Audio benchmarks start from 16 kHz mono samples (`fixtures/speech-16k.wav`), so no resampling is timed either.

## Model-specific differences

- **CLIP**: the `text_model.onnx` export only accepts batch size 1 and a fixed length of 77 tokens, so inference4j
  and the onnxruntime script run the text encoder once per label on 77 tokens. The `transformers` pipeline encodes
  the three labels as one batch padded to the longest label (about 7 tokens), which is most of its lead.
- **Wav2Vec2**: PyTorch runs this model about 2.3x faster than ONNX Runtime 1.28 on the same machine and threads;
  inference4j and the onnxruntime script are within 1% of each other, so the gap is in the runtime and graph, not
  in the Java side.
- **Silero VAD**: 344 model calls per run (one per 512-sample window). Python's onnxruntime binding has about 7 us
  less overhead per call than the ONNX Runtime Java API, which explains the 8 to 10% gap; calling the ORT Java API
  directly is as slow as inference4j (`./gradlew runProfile --args=silero`).
- **RTMO-s**: the ORT script ports `RtmoPoseDetector` (OpenCV bilinear top-left letterbox to 640x640, pad 114, raw
  BGR; score filter; boxes and keypoints divided by the scale and clamped; greedy NMS). The original-library run is
  `rtmlib` 0.0.16 loading the same `model.onnx` (not its default Body7 checkpoint) with the Java default thresholds
  (score 0.5, NMS IoU 0.65) and a 4 / 1 thread session; rtmlib letterboxes and runs NMS its own way, on onnxruntime.
  MMPose, the authors' library, needs mmcv built from source and is not used.
- **SAM 2.1**: the timed call is `encode(image)` plus `segment(features, point)`, the image encoder being nearly all
  of it. The ORT script is a numpy port of `Sam2Segmenter` (Pillow bilinear resize to 1024, ImageNet normalization,
  point scaled to 1024, highest-IoU mask resized back); `transformers` runs `Sam2Processor`, `Sam2Model` and
  `post_process_masks`. Masks agree to 4 pixels out of 59,850. PyTorch is about 20% faster than ONNX Runtime here,
  for inference4j and Python alike.
- **PP-OCRv6 tiny**: `text.jpg` holds one text line ("PEPSI"), so a call is one detection and one recognition pass.
  The ORT script uses PaddleOCR's own routines, which the Java classes port: `DetResizeForTest` (864x480),
  `DBPostProcess` with OpenCV `findContours` and pyclipper unclip, `sorted_boxes`, the minimum-area-rectangle
  perspective crop, height-48 recognition input and CTC greedy decoding with the dictionary from `inference.yml`.
  inference4j finds the text components with its own 8-connected flood fill instead of `findContours` and does the
  resize, crop and normalization on `BufferedImage`s; it takes about 4 ms (19%) longer. This gap has not been
  profiled yet.
- **DeBERTa zero-shot**: inference4j and the ORT script score the three (text, hypothesis) pairs as one padded batch
  of three; the `transformers` zero-shot pipeline runs one forward pass per label (batch size 1). Same scores.
- **GLiNER**: the ORT script ports `GlinerEntityRecognizer`'s word splitting, prompt layout, span decoding and
  overlap removal to numpy (not the `gliner` package's own ONNX path), so both sides do the same work; the `gliner`
  package runs PyTorch with its own processing. Entities and scores agree to four decimals on every side.
- **Punctuation**: `punctuators` 0.0.7 runs the same ONNX graph (identical SHA-256) through onnxruntime 1.28.0; the
  script gives its session the shared 4 / 1 threads (the library asks for CUDA, then CPU with default threads) and
  loads the file names from the model card. Most of its 10x overhead is per-call setup (a dataset, a SentencePiece
  call and a PyTorch `DataLoader` on every `infer`), not the graph.
- **Marian, Flan-T5, GPT-2**: greedy decoding with a KV cache on every side, stopping at EOS (GPT-2: 32 new tokens).
  The ORT scripts follow inference4j's `GenerationEngine`: encoder input is the tokens plus EOS, the first decoder
  step fills the cross-attention cache and `decoder_with_past_model.onnx` runs every later step; GPT-2 prefills the
  prompt, then decodes one token per call. `transformers` runs `generate(num_beams=1)` (Marian's generation config
  otherwise uses 4 beams). All three sides produce the same text and token count. Flan-T5 is 13% slower in
  inference4j than in the ORT script (32 vs 28 ms for 17 decoder calls); not profiled yet.
- **Moonshine streaming**: the ORT script ports `MoonshineModel` (frontend on the whole 1280-sample chunks, encoder,
  adapter, cross-attention cache, greedy decoding with a self-attention cache, at most 6.5 tokens per second of
  audio). inference4j runs the 8-bit quantized `.ort` graphs of `moonshine-ai/moonshine-voice-assets`; the
  `transformers` run (`moonshine-ai/moonshine-streaming-{tiny,small}`, whole clip, float32, greedy) has different
  weights, which explains both its 10 to 20% lead and its transcript: the quantized tiny model makes two word errors
  ("America", "as what") that the float32 model does not.
- **Kitten TTS 2 nano and Kokoro 82M**: the Python ORT scripts phonemize with `misaki.en.G2P(trf=False)` (the front
  end inference4j's `EnglishPhonemizer` ports; the phonemes are identical on both inputs), then follow the Java
  wrappers: chunking, input ids, style row (Kitten: input ids minus one; Kokoro: phonemes minus one), speed 1,
  default voice (Kitten `eleanor`, Kokoro `af_heart`), and Kitten's clip, trim, fade and gap steps. Each input fits
  one chunk. Kitten's graph draws unseeded noise, so its waveform changes from run to run; the length does not.
  The `kittenml` run uses the upstream repository at the revision inference4j mirrors (same graph and voices) and
  its own front end; its onnxruntime sessions are given the shared 4 / 1 threads. The `kokoro` run is KPipeline with
  PyTorch and the float32 weights, with the espeak-ng fallback disabled (it aborts the process on macOS when
  espeakng-loader cannot find its data); inference4j and the ORT script run the int8 ONNX graph, which ONNX Runtime
  executes about 5x slower than PyTorch runs the float32 model on this CPU. inference4j is 7 to 13% slower than the
  ORT script on Kokoro, whose run-to-run spread is large (standard deviation 100 to 400 ms); not profiled yet.
- **English phonemizer**: inference4j's `EnglishPhonemizer` (misaki US lexicons, a heuristic part-of-speech tagger,
  the BART fallback for unknown words, unused here) against `misaki` with spaCy's `en_core_web_sm` tagger. Both
  return the same phonemes on both inputs; misaki runs a spaCy pipeline (tokenizer, tagger) on every call.

## Models not measured yet

The `onnxruntime-genai` models (Phi-3 Mini, Phi-3.5 Vision, Phi-4 Mini, Qwen3, Qwen3-VL, SmolLM3) need a separate
benchmark family: a different engine, larger downloads, and metrics such as time to first token and tokens per
second at longer outputs. `benchmark_phi_vision.py` is an early script for that. Depth estimation (Depth Anything V2)
is not measured either.
