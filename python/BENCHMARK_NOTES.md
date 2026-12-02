# inference4j Benchmark Notes

## Benchmark Approach

The Python benchmarks use the **canonical Python frameworks** for each model — the way the community actually runs them. inference4j uses ONNX Runtime on the Java side. This comparison answers: *"How does inference4j compare to how Python developers actually run these models?"*

## Model Runtime Matrix

| Benchmark | Python Framework | Java Runtime (inference4j) | Same ONNX Model? |
|-----------|-----------------|---------------------------|-------------------|
| ResNet-50 | PyTorch (`transformers` pipeline) | ONNX Runtime | No |
| EfficientNet-Lite4 | PyTorch (`timm`) | ONNX Runtime | No |
| YOLOv8n | PyTorch (`ultralytics`) | ONNX Runtime | No |
| YOLO26n | PyTorch (`transformers`, RT-DETR proxy) | ONNX Runtime | No (different model) |
| CLIP ViT-B/32 | PyTorch (`transformers` pipeline) | ONNX Runtime | No |
| Wav2Vec2 | PyTorch (`transformers` pipeline) | ONNX Runtime | No |
| Silero VAD | PyTorch (`torch.hub`) | ONNX Runtime | No |
| all-MiniLM-L6-v2 | PyTorch (`sentence-transformers`) | ONNX Runtime | No |
| ms-marco-MiniLM-L-6-v2 | PyTorch (`sentence-transformers`) | ONNX Runtime | No |
| DistilBERT SST-2 | PyTorch (`transformers` pipeline) | ONNX Runtime | No |
| CRAFT | ONNX Runtime | ONNX Runtime | Yes |

## What This Measures

- **Primary question:** Framework-level comparison — inference4j (Java/ONNX) vs the standard Python developer experience
- **Not measured:** Pure JVM vs CPython runtime overhead (would require same ONNX models + onnxruntime on both sides)
- CRAFT is the only true apples-to-apples ONNX Runtime comparison

## Generative Models (Parked)

Autoregressive models (Phi-Vision, Phi-3, DeepSeek) need a separate benchmark family due to:
- Different engine: `onnxruntime-genai` vs `onnxruntime`
- Different metrics: tokens/sec, time-to-first-token vs single-pass latency
- Different dependencies and generation loop pattern
- Potential for a `benchmarks_genai/` directory with its own harness

## Initial Python Baseline Results (Feb 2026)

Single run, `--warmup 1 --runs 3`, CPU only, Apple Silicon:

| Model | Framework | Mean (ms) | Trimmed Mean (ms) | Std (ms) |
|-------|-----------|----------:|-------------------:|---------:|
| all-MiniLM-L6-v2 | sentence-transformers | 3.4 | 3.3 | 0.3 |
| ms-marco-MiniLM-L-6-v2 | sentence-transformers | 5.8 | 5.7 | 0.3 |
| DistilBERT SST-2 | huggingface | 9.9 | 9.7 | 1.3 |
| ResNet-50 | huggingface | 16.9 | 16.6 | 0.7 |
| YOLOv8n | ultralytics | 21.8 | 21.7 | 0.1 |
| CLIP ViT-B/32 | huggingface | 30.7 | 30.7 | 0.5 |
| RT-DETR (YOLO26 proxy) | huggingface | 130.3 | 128.7 | 3.8 |
| EfficientNet-Lite0 | timm | 252.8 | 243.6 | 22.7 |

*Wav2Vec2, Silero VAD, and CRAFT results pending.*
