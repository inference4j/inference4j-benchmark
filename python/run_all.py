"""Run all inference4j benchmarks and collect results.

Discovers and runs all benchmarks/bench_*.py scripts, then prints a summary table.

Usage:
  python run_all.py
  python run_all.py --warmup 1 --runs 3
  python run_all.py --output-dir ../results
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

BENCHMARKS_DIR = Path(__file__).parent / "benchmarks"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def discover_benchmarks() -> list[Path]:
    """Find all bench_*.py files in the benchmarks directory."""
    scripts = sorted(BENCHMARKS_DIR.glob("bench_*.py"))
    return scripts


def run_benchmark_script(script: Path, warmup: int, runs: int, warmup_seconds: float, output_dir: str) -> bool:
    """Run a single benchmark script as a subprocess.

    Returns True if the script exited successfully.
    """
    cmd = [
        sys.executable, str(script),
        "--warmup", str(warmup),
        "--runs", str(runs),
        "--warmup-seconds", str(warmup_seconds),
        "--output-dir", output_dir,
    ]
    print(f"\n{'='*60}")
    print(f"Running: {script.name}")
    print(f"{'='*60}")
    result = subprocess.run(cmd)
    return result.returncode == 0


def print_summary(output_dir: str) -> None:
    """Print a summary table of all benchmark results."""
    results_path = Path(output_dir)
    if not results_path.exists():
        print("\nNo results directory found.")
        return

    json_files = sorted(results_path.glob("*.json"))
    if not json_files:
        print("\nNo result files found.")
        return

    results = []
    for f in json_files:
        if f.name in ("comparison.json",):
            continue
        with open(f) as fh:
            results.append(json.load(fh))

    if not results:
        return

    # Print summary table
    print(f"\n{'='*80}")
    print("BENCHMARK SUMMARY")
    print(f"{'='*80}")

    header = f"{'Model':<45} {'Median (ms)':>12} {'p95 (ms)':>10} {'Std (ms)':>10}"
    print(header)
    print("-" * len(header))

    for r in sorted(results, key=lambda x: x["task_type"]):
        stats = r["statistics"]
        name = f"{r['model_name']} [{r['framework']}]"
        if len(name) > 44:
            name = name[:41] + "..."
        if "median_seconds" not in stats:
            continue
        print(f"{name:<45} {stats['median_seconds']*1000:>12.2f} "
              f"{stats['p95_seconds']*1000:>10.2f} "
              f"{stats['std_seconds']*1000:>10.2f}")

    print(f"\nResults saved to: {results_path}/")


def main():
    parser = argparse.ArgumentParser(description="Run all inference4j benchmarks")
    parser.add_argument("--warmup", type=int, default=5, help="Number of warmup runs")
    parser.add_argument("--runs", type=int, default=50, help="Number of measured runs")
    parser.add_argument("--warmup-seconds", type=float, default=2.0, help="Minimum warm-up time in seconds")
    parser.add_argument("--output-dir", default=str(RESULTS_DIR), help="Output directory")
    parser.add_argument("--skip", nargs="*", default=[], help="Benchmark names to skip (e.g., craft clip_ort)")
    args = parser.parse_args()

    scripts = discover_benchmarks()
    if not scripts:
        print("No benchmark scripts found in benchmarks/")
        sys.exit(1)

    print(f"Found {len(scripts)} benchmarks:")
    for s in scripts:
        print(f"  - {s.name}")

    succeeded = 0
    failed = 0
    skipped = 0

    for script in scripts:
        # Check if this benchmark should be skipped
        bench_name = script.stem.replace("bench_", "")
        if bench_name in args.skip:
            print(f"\nSkipping: {script.name}")
            skipped += 1
            continue

        ok = run_benchmark_script(script, args.warmup, args.runs, args.warmup_seconds, args.output_dir)
        if ok:
            succeeded += 1
        else:
            failed += 1
            print(f"  FAILED: {script.name}")

    print(f"\n{'='*60}")
    print(f"Completed: {succeeded} succeeded, {failed} failed, {skipped} skipped")
    print(f"{'='*60}")

    print_summary(args.output_dir)

    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
