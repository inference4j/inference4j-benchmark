"""Generate the static SVG charts in results/charts/ from the result JSON files.

One latency chart per model family, each comparing inference4j, Python onnxruntime on the same ONNX file and
Python with the model's original library (bars: median, thin whisker: p95, log scale where values span decades):

  vision.svg               image classification, CLIP, object detection (inference4j only), pose, SAM 2,
                           text detection, OCR
  text.svg                 embeddings, reranking, classification, zero-shot, prompt injection, NER and PII,
                           punctuation
  generation.svg           translation, summarization and GPT-2: generated tokens per second
  speech-recognition.svg   Wav2Vec2, Moonshine, Silero VAD
  text-to-speech.svg       Kitten and Kokoro real-time factor
  detectors-ap-latency.svg COCO subset AP vs median latency for the object detector presets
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

from compare import JAVA, ORIGINAL, ORT, per_model_rows  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

# Categorical slots in fixed order (inference4j, Python onnxruntime, Python original library)
SERIES = [
    (JAVA, "inference4j", "#257de0"),
    (ORT, "Python: ONNX Runtime", "#f47230"),
    (ORIGINAL, "Python: PyTorch, transformers or other", "#00b894"),
]
# Object detectors measured by the detector runner (inference4j only, 100 calls over 10 COCO images)
DETECTORS = {
    "inference4j/yolov8n": "YOLOv8n",
    "inference4j/yolo26n": "YOLO26n",
    "inference4j/dfine-nano-coco": "D-FINE nano",
    "inference4j/rtdetr-v2-r18vd": "RT-DETRv2 R18",
}
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"
LICENSES = {  # weights license per detector family, with marker shape as secondary encoding
    "Apache-2.0": ("#257de0", "o"),
    "AGPL-3.0": ("#f47230", "^"),
}
BAR = 0.26  # bar height; three bars per model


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


def _num(value: float) -> str:
    return f"{value:.0f}" if value >= 100 else f"{value:.1f}" if value >= 10 else f"{value:.2f}"


def _log_axis(ax, values: list[float]) -> None:
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(min(values) / 2.5, max(values) * 4)


def _bars(ax, groups: list[dict], value, whisker, fmt=_num, log: bool = True) -> list[float]:
    """Horizontal grouped bars, one group per entry (top to bottom), up to three series per group.

    value(entry) and whisker(entry) give the bar end and the p95 end for one framework entry. Returns the values.
    """
    values, labels = [], []
    for i, group in enumerate(groups):
        present = [(key, color) for key, _, color in SERIES if key in group["frameworks"]]
        for s, (key, color) in enumerate(present):  # the bars of a group stay centered on its tick
            entry = group["frameworks"][key]
            y = i + (s - (len(present) - 1) / 2) * BAR
            v, w = value(entry), whisker(entry)
            ax.barh(y, v, BAR * 0.86, color=color, zorder=2)
            ax.plot([v, w], [y, y], color=TEXT, linewidth=1, zorder=3)
            values += [v, w]
            labels.append((max(v, w), y, fmt(v)))
    span = max(values)
    for x, y, text in labels:  # value labels just past the bar or whisker end
        ax.text(x * 1.08 if log else x + span * 0.012, y, text, va="center", ha="left", fontsize=7.5, color=TEXT)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([g["tick"] for g in groups], fontsize=8.5)
    ax.set_ylim(len(groups) - 0.5, -0.5)  # first group at the top
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    return values


def _legend(fig, groups: list[dict]) -> None:
    present = {k for g in groups for k in g["frameworks"]}
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for k, _, c in SERIES if k in present]
    fig.legend(handles, [label for k, label, _ in SERIES if k in present], loc="upper left", frameon=False,
               ncol=3, bbox_to_anchor=(0.01, 1 - 0.4 / fig.get_figheight()), fontsize=9)


def _finish(fig, title: str, note: str, out: Path, groups_count: int, top_inches: float = 0.72) -> None:
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", y=0.995)
    fig.text(0.01, 0.008, note, fontsize=7.8, color=TEXT_SECONDARY, va="bottom")
    top = 1 - top_inches / fig.get_figheight()
    bottom = (0.2 + 0.14 * note.count("\n")) / fig.get_figheight()
    fig.tight_layout(rect=(0, bottom, 1, top))
    fig.subplots_adjust(top=top)
    fig.savefig(out, metadata={"Date": None})
    plt.close(fig)
    print(f"Saved {out}")


def _tick(row: dict) -> str:
    library = row.get("original")
    return f"{row['label']}\n{library or 'no original-library run'}"


def _machine(rows: list[dict]) -> str:
    meta = next((r["metadata"] for r in rows if "metadata" in r), {})
    return meta.get("cpu_model", "unknown CPU")


def latency_family_chart(rows: list[dict], title: str, out: Path, extra: list[dict] | None = None,
                         extra_after: str | None = None, extra_note: str = "") -> None:
    groups = [dict(r, tick=_tick(r)) for r in rows]
    if extra:  # insert after the row named by extra_after, else at the end
        at = next((i + 1 for i, g in enumerate(groups) if g["model_id"] == extra_after), len(groups))
        groups[at:at] = extra
    fig, ax = plt.subplots(figsize=(10, 0.62 * len(groups) + 1.6))
    values = _bars(ax, groups, lambda e: e["median_ms"], lambda e: e["p95_ms"])
    _log_axis(ax, values)
    ax.set_xlabel("Median latency per call, ms (log scale)")
    _legend(fig, groups)
    _finish(fig, title, f"CPU only, {_machine(rows)}, ONNX Runtime 4 intra-op / 1 inter-op threads, PyTorch 4 / 1. "
                        f"Bars: median; whisker: p95. Second line: the original library.{extra_note}",
            out, len(groups))


def detector_groups(results_dir: Path) -> list[dict]:
    groups = []
    for model_id, label in DETECTORS.items():
        f = results_dir / f"{model_id.replace('/', '_')}_inference4j.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        st = r["statistics"]
        groups.append({"model_id": model_id, "tick": f"{label}\ninference4j only, COCO images",
                       "frameworks": {JAVA: {"median_ms": st["median_seconds"] * 1000,
                                             "p95_ms": st["p95_seconds"] * 1000}}})
    return groups


def generation_chart(rows: list[dict], out: Path) -> None:
    groups = []
    for r in rows:
        tokens = r["frameworks"][JAVA].get("generated_tokens")
        groups.append(dict(r, tick=f"{r['label']}\n{tokens} tokens, {r.get('original') or '-'}"))
    fig, ax = plt.subplots(figsize=(10, 0.75 * len(groups) + 1.6))
    values = _bars(ax, groups, lambda e: e["tokens_per_second"],
                   lambda e: e["generated_tokens"] / e["p95_ms"] * 1000, fmt=lambda v: f"{v:.0f}", log=False)
    ax.set_xlim(0, max(values) * 1.18)
    ax.set_xlabel("Generated tokens per second, whole call (higher is better)")
    _legend(fig, groups)
    _finish(fig, "Text generation: inference4j vs Python",
            f"CPU only, {_machine(rows)}, 4 / 1 threads, greedy decoding with a KV cache on every side. Tokens per "
            "second = generated tokens / median call time\n(tokenization, encoder or prefill, decoding). Whisker: the "
            "same at p95 latency. Second line: tokens per call (the same on every side) and the original library.",
            out, len(groups))


def tts_chart(rows: list[dict], out: Path) -> None:
    synth = [r for r in rows if "phonemizer" not in r["label"]]
    fig, ax = plt.subplots(figsize=(10, 0.75 * max(len(synth), 1) + 1.9))
    groups = []
    for r in synth:
        audio = r["frameworks"][JAVA].get("audio_seconds")
        groups.append(dict(r, tick=f"{r['label']}\n{audio:.1f} s of audio, {r.get('original') or '-'}"))
    values = _bars(ax, groups, lambda e: e["real_time_factor"],
                   lambda e: e["p95_ms"] / 1000 / e["audio_seconds"], fmt=lambda v: f"{v:.3f}")
    _log_axis(ax, values)
    ax.set_xlabel("Real-time factor: call time / audio length (log scale, lower is faster)")
    _legend(fig, groups)
    _finish(fig, "Text to speech: inference4j vs Python",
            f"CPU only, {_machine(rows)}, 4 / 1 threads. Bars: median; whisker: p95. Each side uses its own audio "
            "length; the label shows inference4j's.",
            out, len(groups), top_inches=0.95)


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
    rows = per_model_rows(results_dir)
    family = {}
    for r in rows:
        family.setdefault(r["family"], []).append(r)
    latency_family_chart(family.get("vision", []), "Vision: inference4j vs Python", charts / "vision.svg",
                         extra=detector_groups(results_dir), extra_after="inference4j/clip-vit-base-patch32",
                         extra_note="\nDetectors: detect(BufferedImage), 100 calls over 10 COCO images, "
                                    "no Python latency run (see detectors-ap-latency.svg for accuracy).")
    latency_family_chart(family.get("text", []), "Text: inference4j vs Python", charts / "text.svg")
    generation_chart(family.get("generation", []), charts / "generation.svg")
    latency_family_chart(family.get("speech-recognition", []), "Speech recognition: inference4j vs Python",
                         charts / "speech-recognition.svg", extra_note="\nAll inputs: the same 11 s clip, 16 kHz.")
    tts_chart(family.get("text-to-speech", []), charts / "text-to-speech.svg")
    detector_chart(results_dir, charts / "detectors-ap-latency.svg")


if __name__ == "__main__":
    main()
