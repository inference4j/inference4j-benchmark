"""Join the per-model latency results of both harnesses and print a comparison table.

Reads results/inference4j_<model>_<framework>.json and groups them by inference4j model id into three columns:
inference4j (Java), python-onnxruntime (the same ONNX file in Python) and the model's original Python library
(any other framework name: huggingface, sentence-transformers, timm, silero). Models without a Python result,
such as the object detector runs, are left out. Writes results/comparison.json; charts come from charts.py.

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

# Display order and short names
MODELS = {
    "inference4j/all-MiniLM-L6-v2": "all-MiniLM-L6-v2",
    "inference4j/ms-marco-MiniLM-L-6-v2": "ms-marco-MiniLM-L-6-v2",
    "inference4j/distilbert-base-uncased-finetuned-sst-2-english": "DistilBERT SST-2",
    "inference4j/silero-vad": "Silero VAD",
    "inference4j/efficientnet-lite4": "EfficientNet-Lite4",
    "inference4j/resnet50-v1-7": "ResNet-50",
    "inference4j/clip-vit-base-patch32": "CLIP ViT-B/32",
    "inference4j/wav2vec2-base-960h": "Wav2Vec2 Base",
    "inference4j/craft-mlt-25k": "CRAFT MLT-25K",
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
        row = grouped.setdefault(r["inference4j_model_id"], {"frameworks": {}, "original": None})
        row["frameworks"][column] = {
            "framework": r["framework"],
            "median_ms": round(stats["median_seconds"] * 1000, 3),
            "p95_ms": round(stats["p95_seconds"] * 1000, 3),
            "mean_ms": round(stats["mean_seconds"] * 1000, 3),
            "measured_runs": r["measured_runs"],
            "load_seconds": r["load_seconds"],
        }
        if column == ORIGINAL:
            row["original"] = r["framework"]
        if column == JAVA:
            row["metadata"] = r["metadata"]
    rows = []
    for model_id, row in grouped.items():
        if JAVA not in row["frameworks"] or len(row["frameworks"]) < 2:
            continue
        rows.append({"model_id": model_id, "label": MODELS.get(model_id, model_id.split("/")[-1]), **row})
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

    header = f"{'Model':<24} {'inference4j':>17} {'Python ORT':>17} {'Python original':>17}  {'library':<22} " \
             f"{'i4j / ORT':>9}"
    print("Median / p95 latency in ms")
    print(header)
    print("-" * len(header))
    for row in rows:
        java = row["frameworks"][JAVA]["median_ms"]
        ort = row["frameworks"].get(ORT, {}).get("median_ms")
        ratio = f"{java / ort:.2f}x" if ort else "-"
        print(f"{row['label']:<24} {_cell(row, JAVA):>17} {_cell(row, ORT):>17} {_cell(row, ORIGINAL):>17}  "
              f"{row['original'] or '-':<22} {ratio:>9}")

    out = results_dir / "comparison.json"
    with open(out, "w") as f:
        json.dump([{k: v for k, v in r.items() if k != "metadata"} for r in rows], f, indent=2)
        f.write("\n")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
