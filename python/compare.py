"""Compare Python and Java benchmark results and generate charts.

Reads all JSON files from ../results/ (the repository results folder), joins on inference4j_model_id,
and produces a comparison table and bar chart.

Usage:
  python compare.py
  python compare.py --results-dir ../results
  python compare.py --no-chart
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def load_results(results_dir: str) -> list[dict]:
    """Load all benchmark result JSON files."""
    results_path = Path(results_dir)
    if not results_path.exists():
        print(f"Results directory not found: {results_path}")
        sys.exit(1)

    results = []
    for f in sorted(results_path.glob("*.json")):
        if f.name == "comparison.json":
            continue
        with open(f) as fh:
            results.append(json.load(fh))
    return results


def group_by_model(results: list[dict]) -> dict[str, dict[str, dict]]:
    """Group results by inference4j_model_id and framework.

    Returns: {model_id: {framework: result_dict}}
    """
    grouped = defaultdict(dict)
    for r in results:
        model_id = r["inference4j_model_id"]
        framework = r["framework"]
        grouped[model_id][framework] = r
    return dict(grouped)


def print_comparison_table(grouped: dict[str, dict[str, dict]]) -> None:
    """Print a side-by-side comparison table."""
    print(f"\n{'='*100}")
    print("COMPARISON: Python vs Java")
    print(f"{'='*100}")

    header = (f"{'Model ID':<45} {'Python (ms)':>12} {'Java (ms)':>11} "
              f"{'Speedup':>8} {'Framework':<20}")
    print(header)
    print("-" * len(header))

    for model_id in sorted(grouped.keys()):
        frameworks = grouped[model_id]

        # Find Python and Java results
        py_result = None
        java_result = None
        for fw, r in frameworks.items():
            # Java results will have framework like "inference4j"
            if fw == "inference4j":
                java_result = r
            else:
                py_result = r

        py_ms = py_result["statistics"]["trimmed_mean_seconds"] * 1000 if py_result else None
        java_ms = java_result["statistics"]["trimmed_mean_seconds"] * 1000 if java_result else None

        py_str = f"{py_ms:.1f}" if py_ms is not None else "—"
        java_str = f"{java_ms:.1f}" if java_ms is not None else "—"

        if py_ms and java_ms:
            speedup = py_ms / java_ms
            speedup_str = f"{speedup:.2f}x"
        else:
            speedup_str = "—"

        fw_str = py_result["framework"] if py_result else (java_result["framework"] if java_result else "")

        # Truncate model ID if needed
        display_id = model_id if len(model_id) <= 44 else model_id[:41] + "..."

        print(f"{display_id:<45} {py_str:>12} {java_str:>11} {speedup_str:>8} {fw_str:<20}")


def generate_chart(grouped: dict[str, dict[str, dict]], output_dir: str) -> None:
    """Generate a bar chart comparing Python vs Java latency."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not installed — skipping chart generation.")
        print("Install with: pip install matplotlib")
        return

    models = []
    py_times = []
    java_times = []

    for model_id in sorted(grouped.keys()):
        frameworks = grouped[model_id]
        py_result = None
        java_result = None
        for fw, r in frameworks.items():
            if fw == "inference4j":
                java_result = r
            else:
                py_result = r

        short_name = model_id.split("/")[-1]
        models.append(short_name)
        py_times.append(py_result["statistics"]["trimmed_mean_seconds"] * 1000 if py_result else 0)
        java_times.append(java_result["statistics"]["trimmed_mean_seconds"] * 1000 if java_result else 0)

    x = range(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(14, 7))

    if any(t > 0 for t in py_times):
        bars_py = ax.bar([i - width / 2 for i in x], py_times, width, label="Python (HuggingFace)", color="#FF6B35")
    if any(t > 0 for t in java_times):
        bars_java = ax.bar([i + width / 2 for i in x], java_times, width, label="Java (inference4j)", color="#2196F3")

    ax.set_ylabel("Latency (ms)")
    ax.set_title("Inference Latency: Python vs Java")
    ax.set_xticks(list(x))
    ax.set_xticklabels(models, rotation=45, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    chart_path = Path(output_dir) / "comparison_chart.png"
    plt.savefig(chart_path, dpi=150)
    print(f"\nChart saved to: {chart_path}")
    plt.close()


def export_comparison(grouped: dict[str, dict[str, dict]], output_dir: str) -> None:
    """Export comparison data as JSON."""
    comparisons = []
    for model_id in sorted(grouped.keys()):
        frameworks = grouped[model_id]
        entry = {"inference4j_model_id": model_id, "frameworks": {}}
        for fw, r in frameworks.items():
            entry["frameworks"][fw] = {
                "trimmed_mean_ms": r["statistics"]["trimmed_mean_seconds"] * 1000,
                "mean_ms": r["statistics"]["mean_seconds"] * 1000,
                "std_ms": r["statistics"]["std_seconds"] * 1000,
                "load_seconds": r["load_seconds"],
            }
        comparisons.append(entry)

    output_path = Path(output_dir) / "comparison.json"
    with open(output_path, "w") as f:
        json.dump(comparisons, f, indent=2)
    print(f"Comparison JSON saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Compare Python vs Java benchmark results")
    parser.add_argument("--results-dir", default=str(RESULTS_DIR), help="Results directory")
    parser.add_argument("--no-chart", action="store_true", help="Skip chart generation")
    args = parser.parse_args()

    results = load_results(args.results_dir)
    if not results:
        print("No result files found.")
        sys.exit(1)

    print(f"Loaded {len(results)} result files.")

    grouped = group_by_model(results)
    print_comparison_table(grouped)

    if not args.no_chart:
        generate_chart(grouped, args.results_dir)

    export_comparison(grouped, args.results_dir)


if __name__ == "__main__":
    main()
