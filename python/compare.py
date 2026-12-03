"""Join the per-model latency results of both harnesses and print a comparison table.

Reads results/inference4j_<model>[-<variant>]_<framework>.json and groups them by inference4j model id and input
variant into three columns: inference4j (Java), python-onnxruntime (the same ONNX file in Python) and the model's
original Python library (any other framework name: huggingface, sentence-transformers, timm, silero, gliner, ...).
Models without a Python result, such as the object detector runs, are left out. Generative models also get tokens
per second (generated tokens / median latency) and speech synthesis the real-time factor (median latency / audio
seconds), per column. Writes results/comparison.json; charts come from charts.py.

Usage:
  python compare.py
  python compare.py --results-dir ../results
"""

import argparse
import json
import sys
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
JAVA = "inference4j"
ORT = "python-onnxruntime"
ORIGINAL = "original"

# Display order, short names and family (one chart per family in charts.py). Keys are the model id, plus
# "-<variant>" for models measured on more than one input.
MODELS = {
    # vision
    "inference4j/resnet50-v1-7": ("ResNet-50", "vision"),
    "inference4j/efficientnet-lite4": ("EfficientNet-Lite4", "vision"),
    "inference4j/clip-vit-base-patch32": ("CLIP ViT-B/32", "vision"),
    "inference4j/rtmo-s-coco": ("RTMO-s pose", "vision"),
    "inference4j/sam2.1-hiera-tiny": ("SAM 2.1 Hiera Tiny", "vision"),
    "inference4j/craft-mlt-25k": ("CRAFT MLT-25K", "vision"),
    "inference4j/pp-ocrv6-tiny-det": ("PP-OCRv6 tiny OCR", "vision"),
    # text
    "inference4j/all-MiniLM-L6-v2": ("all-MiniLM-L6-v2", "text"),
    "inference4j/ms-marco-MiniLM-L-6-v2": ("ms-marco-MiniLM-L-6-v2", "text"),
    "inference4j/distilbert-base-uncased-finetuned-sst-2-english": ("DistilBERT SST-2", "text"),
    "inference4j/deberta-v3-base-zeroshot-v2.0-c": ("DeBERTa-v3 zero-shot", "text"),
    "inference4j/deberta-v3-base-prompt-injection-v2": ("DeBERTa-v3 prompt injection", "text"),
    "inference4j/gliner-small-v2.1": ("GLiNER small v2.1", "text"),
    "inference4j/gliner-pii-base-v1.0": ("GLiNER PII base v1.0", "text"),
    "inference4j/punctuation-fullstop-truecase-english": ("Punctuation + true-casing", "text"),
    # generation
    "inference4j/opus-mt-en-de": ("opus-mt-en-de", "generation"),
    "inference4j/flan-t5-small": ("Flan-T5 small", "generation"),
    "inference4j/gpt2": ("GPT-2", "generation"),
    # speech recognition
    "inference4j/wav2vec2-base-960h": ("Wav2Vec2 Base", "speech-recognition"),
    "inference4j/moonshine-streaming-tiny-en": ("Moonshine streaming tiny", "speech-recognition"),
    "inference4j/moonshine-streaming-small-en": ("Moonshine streaming small", "speech-recognition"),
    "inference4j/silero-vad": ("Silero VAD", "speech-recognition"),
    # text to speech
    "inference4j/kitten-tts-2-nano-en-sentence": ("Kitten TTS 2 nano, sentence", "text-to-speech"),
    "inference4j/kitten-tts-2-nano-en-paragraph": ("Kitten TTS 2 nano, paragraph", "text-to-speech"),
    "inference4j/kokoro-82m-v1.0-sentence": ("Kokoro 82M, sentence", "text-to-speech"),
    "inference4j/kokoro-82m-v1.0-paragraph": ("Kokoro 82M, paragraph", "text-to-speech"),
    "inference4j/g2p-en-us-sentence": ("English phonemizer, sentence", "text-to-speech"),
    "inference4j/g2p-en-us-paragraph": ("English phonemizer, paragraph", "text-to-speech"),
}


def load_results(results_dir: Path) -> list[dict]:
    results = []
    for f in sorted(results_dir.glob("inference4j_*.json")):
        with open(f) as fh:
            results.append(json.load(fh))
    return results


def per_model_rows(results_dir: Path) -> list[dict]:
    """One row per model that has a Java and at least one Python result, in display order."""
    grouped: dict[str, dict] = {}
    for r in load_results(results_dir):
        stats = r["statistics"]
        if "median_seconds" not in stats:
            continue
        column = r["framework"] if r["framework"] in (JAVA, ORT) else ORIGINAL
        key = r["inference4j_model_id"] + (f"-{r['variant']}" if r.get("variant") else "")
        row = grouped.setdefault(key, {"frameworks": {}, "original": None})
        entry = {
            "framework": r["framework"],
            "median_ms": round(stats["median_seconds"] * 1000, 3),
            "p95_ms": round(stats["p95_seconds"] * 1000, 3),
            "mean_ms": round(stats["mean_seconds"] * 1000, 3),
            "measured_runs": r["measured_runs"],
            "load_seconds": r["load_seconds"],
        }
        out = r.get("output_metrics") or {}
        if out.get("generated_tokens"):
            entry["generated_tokens"] = out["generated_tokens"]
            entry["tokens_per_second"] = round(out["generated_tokens"] / stats["median_seconds"], 1)
        if out.get("audio_seconds") and r["task_type"] == "text-to-speech":
            entry["audio_seconds"] = round(out["audio_seconds"], 3)
            entry["real_time_factor"] = round(stats["median_seconds"] / out["audio_seconds"], 4)
        row["frameworks"][column] = entry
        if column == ORIGINAL:
            row["original"] = r["framework"]
        if column == JAVA:
            row["metadata"] = r["metadata"]
    rows = []
    for model_id, row in grouped.items():
        if JAVA not in row["frameworks"] or len(row["frameworks"]) < 2:
            continue
        label, family = MODELS.get(model_id, (model_id.split("/")[-1], "other"))
        rows.append({"model_id": model_id, "label": label, "family": family, **row})
    order = list(MODELS)
    rows.sort(key=lambda r: order.index(r["model_id"]) if r["model_id"] in order else len(order))
    return rows


def _cell(row: dict, column: str) -> str:
    v = row["frameworks"].get(column)
    return f"{v['median_ms']:.2f} / {v['p95_ms']:.2f}" if v else "-"


def main():
    parser = argparse.ArgumentParser(description="Compare Java and Python per-model latency results")
    parser.add_argument("--results-dir", default=str(RESULTS_DIR), help="Results directory")
    args = parser.parse_args()
    results_dir = Path(args.results_dir)

    rows = per_model_rows(results_dir)
    if not rows:
        print("No per-model results with both a Java and a Python run.")
        sys.exit(1)

    header = f"{'Model':<30} {'inference4j':>17} {'Python ORT':>17} {'Python original':>17}  {'library':<22} " \
             f"{'i4j / ORT':>9}"
    print("Median / p95 latency in ms")
    print(header)
    print("-" * len(header))
    for row in rows:
        java = row["frameworks"][JAVA]["median_ms"]
        ort = row["frameworks"].get(ORT, {}).get("median_ms")
        ratio = f"{java / ort:.2f}x" if ort else "-"
        print(f"{row['label']:<30} {_cell(row, JAVA):>17} {_cell(row, ORT):>17} {_cell(row, ORIGINAL):>17}  "
              f"{row['original'] or '-':<22} {ratio:>9}")

    out = results_dir / "comparison.json"
    with open(out, "w") as f:
        json.dump([{k: v for k, v in r.items() if k != "metadata"} for r in rows], f, indent=2)
        f.write("\n")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
