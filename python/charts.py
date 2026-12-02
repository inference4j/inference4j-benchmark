"""Generate the static SVG charts in results/charts/ from the result JSON files.

  latency-per-model.svg   median latency per model: inference4j, Python onnxruntime on the same ONNX file,
                          Python with the model's original library (log scale, p95 as a thin whisker)
  detectors-ap-latency.svg  COCO subset AP vs median latency for the object detector presets
                          (results/coco191/detectors-191.json), marked by weights license

Charts use a white background and dark text, so they read the same on light and dark pages.

Usage:
  python charts.py
  python charts.py --results-dir ../results
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

from compare import ORIGINAL, per_model_rows  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

# Categorical slots in fixed order (inference4j, Python onnxruntime, Python original library)
SERIES = [
    ("inference4j", "inference4j (Java)", "#257de0"),
    ("python-onnxruntime", "Python onnxruntime, same ONNX file", "#f47230"),
    (ORIGINAL, "Python, original library", "#00b894"),
]
CHART_LABELS = {  # short enough to sit under a group of three bars
    "inference4j/all-MiniLM-L6-v2": "MiniLM-L6\nembeddings",
    "inference4j/ms-marco-MiniLM-L-6-v2": "ms-marco MiniLM\nreranker",
    "inference4j/distilbert-base-uncased-finetuned-sst-2-english": "DistilBERT\nSST-2",
    "inference4j/silero-vad": "Silero VAD",
    "inference4j/efficientnet-lite4": "EfficientNet\nLite4",
    "inference4j/resnet50-v1-7": "ResNet-50",
    "inference4j/clip-vit-base-patch32": "CLIP\nViT-B/32",
    "inference4j/wav2vec2-base-960h": "Wav2Vec2\nBase 960h",
    "inference4j/craft-mlt-25k": "CRAFT\nMLT-25K",
}
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"
LICENSES = {  # weights license per detector family, with marker shape as secondary encoding
    "Apache-2.0": ("#257de0", "o"),
    "AGPL-3.0": ("#f47230", "^"),
}


def _style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "axes.edgecolor": TEXT_SECONDARY,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.fonttype": "path",
        "svg.hashsalt": "inference4j-benchmark",  # stable ids, so regenerated files diff cleanly
    })


def _ms(value: float) -> str:
    return f"{value:.0f}" if value >= 100 else f"{value:.1f}" if value >= 10 else f"{value:.2f}"


def latency_chart(results_dir: Path, out: Path) -> None:
    rows = per_model_rows(results_dir)
    fig, ax = plt.subplots(figsize=(13, 5.8))
    width = 0.27
    for s, (key, label, color) in enumerate(SERIES):
        offset = (s - 1) * width
        for i, row in enumerate(rows):
            result = row["frameworks"].get(key)
            if result is None:
                continue
            median, p95 = result["median_ms"], result["p95_ms"]
            ax.bar(i + offset, median, width * 0.92, color=color, label=label,
                   zorder=2)
            ax.plot([i + offset] * 2, [median, p95], color=TEXT, linewidth=1, zorder=3)
            ax.text(i + offset, p95 * 1.08, _ms(median), ha="center", va="bottom", fontsize=7.5, color=TEXT,
                    rotation=90)
    # one legend entry per series
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend([unique[label] for _, label, _ in SERIES if label in unique],
              [label for _, label, _ in SERIES if label in unique],
              loc="upper left", frameon=False, ncol=3, bbox_to_anchor=(0, 1.1))
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(0.5, max(r["frameworks"][k]["p95_ms"] for r in rows for k in r["frameworks"]) * 3)
    ax.set_ylabel("Median latency per call, ms (log scale)")
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([f"{CHART_LABELS.get(r['model_id'], r['label'])}\n{r['original'] or '(no original run)'}"
                        for r in rows], fontsize=7.8)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    meta = rows[0]["metadata"]
    fig.text(0.01, 0.01,
             f"CPU only, {meta.get('cpu_model', 'unknown CPU')}, ONNX Runtime 4 intra-op / 1 inter-op threads, "
             f"PyTorch 4 / 1. Bars: median; whisker: p95. Second line under each model: the original library.",
             fontsize=8, color=TEXT_SECONDARY)
    fig.suptitle("Per-model latency: inference4j vs Python", x=0.01, ha="left", fontsize=13, fontweight="bold",
                 y=0.99)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(out, metadata={"Date": None})
    plt.close(fig)
    print(f"Saved {out}")


def detector_chart(results_dir: Path, out: Path) -> None:
    detectors = json.loads((results_dir / "coco191" / "detectors-191.json").read_text())
    fig, ax = plt.subplots(figsize=(9, 5.6))
    for license_name, (color, marker) in LICENSES.items():
        points = [d for d in detectors if detector_license(d["key"]) == license_name]
        ax.scatter([d["median_ms"] for d in points], [d["ap_inference4j"] for d in points], s=70, color=color,
                   marker=marker, edgecolors="white", linewidths=1.5, zorder=3, label=f"{license_name} weights")
    for d in detectors:
        dx, ha = (6, "left")
        if d["key"] in ("picodet-s", "dfine-large"):
            dx, ha = (-6, "right")
        dy = {"yolo26n": 4}.get(d["key"], 0)
        ax.annotate(d["key"], (d["median_ms"], d["ap_inference4j"]), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="center", fontsize=8.5, color=TEXT)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if v in (20, 50, 200) else ""))
    ax.set_xlabel("Median latency per image, ms (log scale)")
    ax.set_ylabel("AP@[.5:.95], COCO val2017 500-image subset")
    ax.grid(color=GRID, linewidth=0.8, zorder=0)
    ax.legend(loc="lower right", frameon=False)
    fig.suptitle("Object detectors: accuracy vs latency (inference4j)", x=0.01, ha="left", fontsize=13,
                 fontweight="bold")
    fig.text(0.01, 0.01, "detect(BufferedImage) with preset defaults, CPU only, ONNX Runtime 4 intra-op / 1 "
                         "inter-op threads. Subset AP, not comparable with full-set figures.",
             fontsize=8, color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, metadata={"Date": None})
    plt.close(fig)
    print(f"Saved {out}")


def detector_license(key: str) -> str:
    return "AGPL-3.0" if key.startswith(("yolov8", "yolo26")) else "Apache-2.0"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SVG charts from the result JSON files")
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    args = parser.parse_args()
    results_dir = Path(args.results_dir)
    charts = results_dir / "charts"
    charts.mkdir(parents=True, exist_ok=True)
    _style()
    latency_chart(results_dir, charts / "latency-per-model.svg")
    detector_chart(results_dir, charts / "detectors-ap-latency.svg")


if __name__ == "__main__":
    main()
