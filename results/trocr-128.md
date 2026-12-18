# Handwriting recognition: TrOCR presets on IAM lines, with PP-OCRv6 for contrast (inference4j#128)

Run 2026-12-17. One recognizer per JVM / Python process, sequential.

## Setup

- Machine: 12th Gen Intel(R) Core(TM) i5-12400 (12 logical cores), 31 GB, Linux 7.3.8-200.fc44.x86_64 (amd64). The PyTorch
  reference ran on its NVIDIA GeForce GTX 1650; everything else on the CPU.
- Java: OpenJDK 64-Bit Server VM 25.0.5.1+2; inference4j-core built from the branch of inference4j#273 (0d4abc0) via
  `publishToMavenLocal -Pversion=0.16.0-trocr128`; ONNX Runtime Java 1.28.0, CPU EP.
- Python: 3.12.13, transformers 4.57.6, torch 2.16.0 (CUDA), Pillow 13.0.0, datasets 3.6.0, jiwer 3.1.0.
- ORT threads (Java): intra-op 4, inter-op 1.
- Models: the TrOCR exports of onnx-exporter#41, staged in the inference4j cache layout
  (`INFERENCE4J_CACHE_DIR`, `INFERENCE4J_OFFLINE=true`), since they are not on Hugging Face yet. PP-OCRv6 from
  `huggingface.co/inference4j`.

### Lines

- `python/iam128/make_subset.py`: 500 lines sampled with a fixed seed from the 2,915 lines of the test split of
  `Teklia/IAM-line` (the IAM Handwriting Database as line images) at revision `fbdad975`. English handwriting,
  grayscale JPEG, 128 px high, 294 to 3682 px wide.
- Each line is written as an RGB PNG, so Java and Python decode the same pixels, and each recognizer reads the line
  image directly: no detector, no crop.
- IAM is published for non-commercial research. The lines and what the recognizers read stay in a scratch folder;
  `results/iam128/summary.json` holds the numbers and the indices of the sampled lines.

### Accuracy

- Character and word error rate (jiwer): edit distance to the dataset's transcription over its length, summed
  over the lines.
- "Ignoring spaces" removes every space from both sides first. IAM transcribes punctuation as separate words
  (`start .`). TrOCR learned that convention and PP-OCRv6 did not, so only this column compares the two families
  fairly; for the same reason the PP-OCRv6 word error rates overstate its mistakes.
- TrOCR decodes greedily, at most 64 new tokens (the inference4j default). The TrOCR authors report 4.22% (small)
  and 3.42% (base) on the full test set with beam search; this run is not comparable with theirs.

### Latency

`recognize(BufferedImage)` with the preset's defaults and 4 ORT threads. Includes the resize, inference and
decoding; excludes PNG decoding. 5 warm-up runs, then 50 timed runs cycling over the first 10 lines of the sample
(1107 to 2454 px wide, 5 to 17 words). Median and p95 (nearest rank). Raw runs:
`inference4j_<model>_inference4j.json` in this folder. A TrOCR line costs one encoder run plus one decoder run
per token, so its time grows with the text; the printed presets write longer, wrong texts on these lines.

## Results

| Preset | Median ms | p95 ms | CER % | CER % ignoring spaces | WER % |
|---|---:|---:|---:|---:|---:|
| `TrOcrRecognizer.smallHandwritten()` | 174.9 | 217.3 | 5.98 | 6.53 | 13.20 |
| `TrOcrRecognizer.baseHandwritten()` | 742.7 | 845.6 | 4.64 | 5.01 | 11.41 |
| `TrOcrRecognizer.smallPrinted()` | 188.2 | 226.6 | 82.96 | 96.53 | 99.46 |
| `TrOcrRecognizer.basePrinted()` | 933.1 | 1136.3 | 81.88 | 95.52 | 99.28 |
| `PaddleTextRecognizer.small()` | 21.5 | 28.3 | 15.31 | 14.18 | 51.45 |
| `PaddleTextRecognizer.tiny()` | 7.4 | 9.9 | 22.46 | 22.28 | 67.06 |

- The handwritten presets read handwriting; nothing else here does. The base model makes about a fifth fewer
  character errors than the small one and takes about four times as long.
- The printed presets were fine-tuned on receipts (SROIE) transcribed in capitals: on handwriting they return
  capitals and mostly wrong text. Their rows show what happens when the wrong preset is used, and they carry the
  parity check below.
- PP-OCRv6 small, trained on printed text, misreads about one character in seven of these lines; it is 8 times
  faster than TrOCR small.

## Agreement with transformers

`python/iam128/ref_trocr.py`: Hugging Face `transformers` `VisionEncoderDecoderModel.generate` on the original
PyTorch checkpoints (`microsoft/trocr-*` at the revisions the exports were made from), greedy, at most 64 new
tokens, the checkpoint's own image processor and tokenizer. Confidence on both sides is the mean softmax
probability of the tokens read.

| Preset | Lines with the same text | max abs confidence difference | CER % inference4j | CER % transformers |
|---|---:|---:|---:|---:|
| `TrOcrRecognizer.smallHandwritten()` | 500 / 500 | 2.1e-05 | 5.98 | 5.98 |
| `TrOcrRecognizer.baseHandwritten()` | 500 / 500 | 1.2e-05 | 4.64 | 4.64 |
| `TrOcrRecognizer.smallPrinted()` | 500 / 500 | 8.0e-06 | 82.96 | 82.96 |
| `TrOcrRecognizer.basePrinted()` | 500 / 500 | 4.1e-06 | 81.88 | 81.88 |

`TrOcrRecognizer` turns each line gray before reading it; these lines are gray already, so the conversion changes
nothing here. On colored lines it does: see the OCR page of the inference4j documentation.

## Gray files (inference4j#271)

The same 500 lines written as gray PNG files instead of RGB ones are read differently before
inference4j#272, because `BufferedImage.getRGB` converts gray levels from linear light. Lines read with the same
text as for the RGB file:

| Preset | Before #272 | With #272 |
|---|---:|---:|
| `TrOcrRecognizer.smallHandwritten()` | 343 / 500 | 500 / 500 |
| `TrOcrRecognizer.baseHandwritten()` | 407 / 500 | 500 / 500 |
| `PaddleTextRecognizer.small()` | 227 / 500 | 500 / 500 |

## Reproducing

```
# lines and reference (Python, main environment plus datasets and jiwer)
python python/iam128/make_subset.py --out $IAM
python python/iam128/ref_trocr.py --lines-dir $IAM

# one preset per JVM
cd java
for p in trocr-small-handwritten trocr-base-handwritten trocr-small-printed trocr-base-printed \
         pp-ocrv6-small-rec pp-ocrv6-tiny-rec; do
  ./gradlew runRecognizers --args="--preset $p --mode both --lines-dir $IAM --out-dir $IAM/java"
done

python python/iam128/evaluate.py --lines-dir $IAM --java-dir $IAM/java --summary results/iam128/summary.json
```
