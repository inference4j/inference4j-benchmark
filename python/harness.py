"""Shared benchmark harness for inference4j performance comparison."""

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

# Shared results folder at the repository root (python/../results).
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"

# Thread settings shared with the Java side (java/.../Threads.java): ONNX Runtime 4 intra-op / 1 inter-op,
# PyTorch 4 intra-op / 1 inter-op.
INTRA_OP_THREADS = 4
INTER_OP_THREADS = 1

# The inference4j model cache: INFERENCE4J_CACHE_DIR if set (as in inference4j), else ~/.cache/inference4j.
INFERENCE4J_CACHE = Path(os.environ.get("INFERENCE4J_CACHE_DIR") or Path.home() / ".cache" / "inference4j")

# Framework name of the onnxruntime runs on the inference4j ONNX files; the original-library runs keep the
# library's name (huggingface, sentence-transformers, timm, silero).
ORT_FRAMEWORK = "python-onnxruntime"

_THREAD_SETTINGS: dict[str, Any] = {}


def pin_torch_threads() -> None:
    """Pin PyTorch to the shared thread settings. Call before the model is loaded."""
    import torch
    torch.set_num_threads(INTRA_OP_THREADS)
    torch.set_num_interop_threads(INTER_OP_THREADS)
    _THREAD_SETTINGS["torch_intra_op_threads"] = torch.get_num_threads()
    _THREAD_SETTINGS["torch_inter_op_threads"] = torch.get_num_interop_threads()


def inference4j_model_file(repo: str, filename: str) -> Path:
    """The file inference4j resolved for a model: the hub snapshot of refs/main, else the legacy cache folder.

    Run the Java benchmark first (or any inference4j code that loads the model) so the file is in the cache.
    """
    hub = INFERENCE4J_CACHE / "hub" / ("models--" + repo.replace("/", "--"))
    ref = hub / "refs" / "main"
    if ref.exists():
        p = hub / "snapshots" / ref.read_text().strip() / filename
        if p.exists():
            return p
    p = INFERENCE4J_CACHE / repo / filename
    if p.exists():
        return p
    raise FileNotFoundError(f"{repo}/{filename} is not in the inference4j cache ({INFERENCE4J_CACHE}); "
                            f"run the Java benchmark first")


def ort_session(path: Path):
    """An onnxruntime CPU session with the shared thread settings and full graph optimization, as inference4j."""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = INTRA_OP_THREADS
    so.inter_op_num_threads = INTER_OP_THREADS
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    _THREAD_SETTINGS["ort_intra_op_threads"] = INTRA_OP_THREADS
    _THREAD_SETTINGS["ort_inter_op_threads"] = INTER_OP_THREADS
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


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
    median_seconds: float
    p95_seconds: float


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
    # Optional: a second input for the same model (for example "sentence" and "paragraph"); part of the file name
    variant: str | None = None
    # Optional: what one call produced (generated tokens, audio seconds), for throughput and real-time factor
    output_metrics: dict[str, Any] | None = None


def _sysctl(name: str) -> str | None:
    try:
        out = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else None
    except (OSError, subprocess.SubprocessError):
        return None


def system_info() -> dict[str, Any]:
    """Host description; the keys match the Java side (SystemInfo.java)."""
    info: dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
        "logical_cores": os.cpu_count(),
    }
    if sys.platform == "darwin":
        info["os"] = f"macOS {platform.mac_ver()[0]}"
        for key, name, cast in [("cpu_model", "machdep.cpu.brand_string", str),
                                ("physical_cores", "hw.physicalcpu", int),
                                ("performance_cores", "hw.perflevel0.physicalcpu", int),
                                ("efficiency_cores", "hw.perflevel1.physicalcpu", int),
                                ("ram_gb", "hw.memsize", lambda v: round(int(v) / 1024 ** 3))]:
            value = _sysctl(name)
            if value is not None:
                info[key] = cast(value)
    elif sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    info["cpu_model"] = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
        try:
            info["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3)
        except (ValueError, OSError):
            pass
    return info


def _collect_metadata() -> dict[str, Any]:
    meta: dict[str, Any] = {
        "python_version": platform.python_version(),
    }
    # Versions of the libraries this process imported (not every installed one)
    for module, key in [("onnxruntime", "onnxruntime_version"), ("torch", "torch_version"),
                        ("transformers", "transformers_version"),
                        ("sentence_transformers", "sentence_transformers_version"),
                        ("tokenizers", "tokenizers_version"), ("timm", "timm_version"),
                        ("numpy", "numpy_version"), ("PIL", "pillow_version"), ("cv2", "opencv_version"),
                        ("gliner", "gliner_version"), ("kokoro", "kokoro_version"), ("misaki", "misaki_version"),
                        ("spacy", "spacy_version"), ("kittenml", "kittenml_version"),
                        ("rtmlib", "rtmlib_version"), ("pyclipper", "pyclipper_version")]:
        mod = sys.modules.get(module)
        if mod is not None and getattr(mod, "__version__", None):
            meta[key] = mod.__version__
    meta.update(_THREAD_SETTINGS)
    meta.update(system_info())
    meta["timestamp"] = datetime.now(timezone.utc).isoformat()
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

    ordered = sorted(times)
    median = statistics.median(ordered)
    # Nearest-rank percentile: the smallest value with at least 95% of the runs at or below it (as in Java)
    p95 = ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]

    return Statistics(
        mean_seconds=round(mean, 6),
        trimmed_mean_seconds=round(trimmed_mean, 6),
        std_seconds=round(std, 6),
        min_seconds=round(min_t, 6),
        max_seconds=round(max_t, 6),
        median_seconds=round(median, 6),
        p95_seconds=round(p95, 6),
    )


def run_benchmark(
    model_name: str,
    inference4j_model_id: str,
    task_type: str,
    load_fn: Callable[[], Any],
    infer_fn: Callable[[Any], Any],
    input_description: str,
    warmup: int = 5,
    runs: int = 50,
    warmup_seconds: float = 2.0,
    device: str = "cpu",
    framework: str = "huggingface",
    variant: str | None = None,
) -> BenchmarkResult:
    """Run a benchmark with warmup, timing, and statistics collection.

    Args:
        model_name: Human-readable model name (e.g., "ResNet-50")
        inference4j_model_id: The inference4j model ID (join key)
        task_type: Task type string (e.g., "image-classification")
        load_fn: Callable that loads/initializes the model, returns the model object
        infer_fn: Callable that takes the model and runs one inference pass
        input_description: Description of the input data
        warmup: Minimum number of warm-up runs before measurement
        warmup_seconds: Minimum warm-up time in seconds
        runs: Number of measured runs
        device: Device string (default "cpu")
        framework: Framework name (default "huggingface")
        variant: Optional input variant (for example "sentence"), appended to the result file name

    Returns:
        BenchmarkResult with all timing data and statistics
    """
    print(f"  Loading {model_name}...")
    load_start = time.perf_counter()
    model = load_fn()
    load_seconds = time.perf_counter() - load_start
    print(f"  Loaded in {load_seconds:.3f}s")

    # Warm-up: at least `warmup` calls and at least `warmup_seconds`, the same rule as the Java side
    print(f"  Warming up (at least {warmup} runs and {warmup_seconds:.1f} s)...")
    warmup_done = 0
    warmup_end = time.perf_counter() + warmup_seconds
    while warmup_done < warmup or time.perf_counter() < warmup_end:
        infer_fn(model)
        warmup_done += 1
    print(f"  Warm-up runs: {warmup_done}")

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
    print(f"  Mean: {stats.mean_seconds*1000:.2f}ms | "
          f"Median: {stats.median_seconds*1000:.2f}ms | "
          f"p95: {stats.p95_seconds*1000:.2f}ms | "
          f"Std: {stats.std_seconds*1000:.2f}ms")

    return BenchmarkResult(
        inference4j_model_id=inference4j_model_id,
        framework=framework,
        model_name=model_name,
        task_type=task_type,
        device=device,
        input_description=input_description,
        load_seconds=round(load_seconds, 6),
        warmup_runs=warmup_done,
        measured_runs=runs,
        runs=run_results,
        statistics=stats,
        metadata={**_collect_metadata(), "min_warmup_seconds": warmup_seconds},
        variant=variant,
    )


def _as_json(result: BenchmarkResult) -> dict[str, Any]:
    """The result as a dict; the optional fields are left out when unset, as in the older result files."""
    data = asdict(result)
    for key in ("variant", "output_metrics"):
        if data[key] is None:
            del data[key]
    return data


def save_result(result: BenchmarkResult, output_dir: str = str(RESULTS_DIR)) -> Path:
    """Save a benchmark result to a JSON file: <model id>[-<variant>]_<framework>.json."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    slug = result.inference4j_model_id.replace("/", "_")
    if result.variant:
        slug += f"-{result.variant}"
    filename = f"{slug}_{result.framework}.json"
    path = out / filename
    with open(path, "w") as f:
        json.dump(_as_json(result), f, indent=2)
    print(f"  Saved: {path}")
    return path


def add_benchmark_args(parser: argparse.ArgumentParser) -> None:
    """Add common benchmark CLI arguments to a parser."""
    parser.add_argument("--warmup", type=int, default=5, help="Number of warmup runs")
    parser.add_argument("--runs", type=int, default=50, help="Number of measured runs")
    parser.add_argument("--warmup-seconds", type=float, default=2.0, help="Minimum warm-up time in seconds")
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
        print(json.dumps(_as_json(result), indent=2))
