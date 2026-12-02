"""Shared benchmark harness for inference4j performance comparison."""

import argparse
import json
import platform
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

# Shared results folder at the repository root (python/../results).
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


@dataclass
class RunResult:
    run: int
    seconds: float


@dataclass
class Statistics:
    mean_seconds: float
    trimmed_mean_seconds: float
    std_seconds: float
    min_seconds: float
    max_seconds: float


@dataclass
class BenchmarkResult:
    inference4j_model_id: str
    framework: str
    model_name: str
    task_type: str
    device: str
    input_description: str
    load_seconds: float
    warmup_runs: int
    measured_runs: int
    runs: list[RunResult]
    statistics: Statistics
    metadata: dict[str, Any]


def _collect_metadata() -> dict[str, Any]:
    meta = {
        "python_version": platform.python_version(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    try:
        import torch
        meta["torch_version"] = torch.__version__
    except ImportError:
        pass
    try:
        import transformers
        meta["transformers_version"] = transformers.__version__
    except ImportError:
        pass
    try:
        import sentence_transformers
        meta["sentence_transformers_version"] = sentence_transformers.__version__
    except ImportError:
        pass
    try:
        import ultralytics
        meta["ultralytics_version"] = ultralytics.__version__
    except ImportError:
        pass
    return meta


def _compute_statistics(times: list[float]) -> Statistics:
    mean = statistics.mean(times)
    std = statistics.stdev(times) if len(times) > 1 else 0.0
    min_t = min(times)
    max_t = max(times)

    if len(times) > 2:
        sorted_times = sorted(times)
        trimmed = sorted_times[1:-1]
        trimmed_mean = statistics.mean(trimmed)
    else:
        trimmed_mean = mean

    return Statistics(
        mean_seconds=round(mean, 6),
        trimmed_mean_seconds=round(trimmed_mean, 6),
        std_seconds=round(std, 6),
        min_seconds=round(min_t, 6),
        max_seconds=round(max_t, 6),
    )


def run_benchmark(
    model_name: str,
    inference4j_model_id: str,
    task_type: str,
    load_fn: Callable[[], Any],
    infer_fn: Callable[[Any], Any],
    input_description: str,
    warmup: int = 2,
    runs: int = 5,
    device: str = "cpu",
    framework: str = "huggingface",
) -> BenchmarkResult:
    """Run a benchmark with warmup, timing, and statistics collection.

    Args:
        model_name: Human-readable model name (e.g., "ResNet-50")
        inference4j_model_id: The inference4j model ID (join key)
        task_type: Task type string (e.g., "image-classification")
        load_fn: Callable that loads/initializes the model, returns the model object
        infer_fn: Callable that takes the model and runs one inference pass
        input_description: Description of the input data
        warmup: Number of warmup runs before measurement
        runs: Number of measured runs
        device: Device string (default "cpu")
        framework: Framework name (default "huggingface")

    Returns:
        BenchmarkResult with all timing data and statistics
    """
    print(f"  Loading {model_name}...")
    load_start = time.perf_counter()
    model = load_fn()
    load_seconds = time.perf_counter() - load_start
    print(f"  Loaded in {load_seconds:.3f}s")

    print(f"  Warming up ({warmup} runs)...")
    for _ in range(warmup):
        infer_fn(model)

    print(f"  Measuring ({runs} runs)...")
    run_results = []
    times = []
    for i in range(runs):
        start = time.perf_counter()
        infer_fn(model)
        elapsed = time.perf_counter() - start
        times.append(elapsed)
        run_results.append(RunResult(run=i + 1, seconds=round(elapsed, 6)))

    stats = _compute_statistics(times)
    print(f"  Mean: {stats.mean_seconds*1000:.1f}ms | "
          f"Trimmed: {stats.trimmed_mean_seconds*1000:.1f}ms | "
          f"Std: {stats.std_seconds*1000:.1f}ms")

    return BenchmarkResult(
        inference4j_model_id=inference4j_model_id,
        framework=framework,
        model_name=model_name,
        task_type=task_type,
        device=device,
        input_description=input_description,
        load_seconds=round(load_seconds, 6),
        warmup_runs=warmup,
        measured_runs=runs,
        runs=run_results,
        statistics=stats,
        metadata=_collect_metadata(),
    )


def save_result(result: BenchmarkResult, output_dir: str = str(RESULTS_DIR)) -> Path:
    """Save a benchmark result to a JSON file."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    slug = result.inference4j_model_id.replace("/", "_")
    filename = f"{slug}_{result.framework}.json"
    path = out / filename
    with open(path, "w") as f:
        json.dump(asdict(result), f, indent=2)
    print(f"  Saved: {path}")
    return path


def add_benchmark_args(parser: argparse.ArgumentParser) -> None:
    """Add common benchmark CLI arguments to a parser."""
    parser.add_argument("--warmup", type=int, default=2, help="Number of warmup runs")
    parser.add_argument("--runs", type=int, default=5, help="Number of measured runs")
    parser.add_argument("--output-dir", default=str(RESULTS_DIR), help="Output directory for JSON results")
    parser.add_argument("--json", action="store_true", help="Print JSON result to stdout")


def create_parser(description: str) -> argparse.ArgumentParser:
    """Create an argument parser with common benchmark args."""
    parser = argparse.ArgumentParser(description=description)
    add_benchmark_args(parser)
    return parser


def finish(result: BenchmarkResult, args: argparse.Namespace) -> None:
    """Save result and optionally print JSON."""
    save_result(result, args.output_dir)
    if args.json:
        print(json.dumps(asdict(result), indent=2))
