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

Object detectors are not part of this suite: `java/.../detection/DetectorBenchmarkRunner.java` and `coco191/`
measure them, see `../results/detectors-191.md`.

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

## Generative models (parked)

Autoregressive models (Phi-3, Phi-3.5 Vision, DeepSeek) need a separate benchmark family: a different engine
(`onnxruntime-genai`), different metrics (tokens per second, time to first token) and a generation loop.
`benchmark_phi_vision.py` is an early script for that.
