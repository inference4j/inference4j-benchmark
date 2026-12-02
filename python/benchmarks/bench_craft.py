"""
Benchmark CRAFT text detection using ONNX Runtime.

The craft-text-detector PyPI package is incompatible with recent torchvision
versions (removed model_urls), so we run the CRAFT ONNX model directly via
onnxruntime with manual preprocessing matching the original implementation.

Baseline for comparing against inference4j's CraftTextDetector.

Usage:
  python benchmarks/bench_craft.py
  python benchmarks/bench_craft.py --runs 10
  python benchmarks/bench_craft.py --json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import create_parser, run_benchmark, finish

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from PIL import Image

INFERENCE4J_MODEL_ID = "inference4j/craft-mlt-25k"
HF_REPO = "inference4j/craft-mlt-25k"
ONNX_FILENAME = "model.onnx"
FIXTURES_DIR = Path(__file__).resolve().parent.parent.parent / "fixtures"
IMAGE_PATH = FIXTURES_DIR / "text.jpg"

# CRAFT preprocessing constants (from original implementation)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
TARGET_SIZE = 1280


def _preprocess(image_path):
    """Preprocess image for CRAFT: resize, normalize, transpose to NCHW."""
    img = Image.open(image_path).convert("RGB")
    # Resize maintaining aspect ratio, longest side = TARGET_SIZE
    w, h = img.size
    scale = TARGET_SIZE / max(w, h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    # Round to multiple of 32 (CRAFT requirement)
    new_w = (new_w + 31) // 32 * 32
    new_h = (new_h + 31) // 32 * 32
    img = img.resize((new_w, new_h), Image.BILINEAR)

    arr = np.array(img, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    arr = arr.transpose(2, 0, 1)  # HWC -> CHW
    return np.expand_dims(arr, axis=0)  # Add batch dim


def _count_text_regions(score_map, threshold=0.5):
    """Count text regions from CRAFT score map using simple thresholding."""
    binary = (score_map > threshold).astype(np.uint8)
    # Simple connected component counting via flood fill
    visited = np.zeros_like(binary, dtype=bool)
    count = 0
    for i in range(binary.shape[0]):
        for j in range(binary.shape[1]):
            if binary[i, j] == 1 and not visited[i, j]:
                # BFS flood fill
                queue = [(i, j)]
                visited[i, j] = True
                region_size = 0
                while queue:
                    ci, cj = queue.pop(0)
                    region_size += 1
                    for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        ni, nj = ci + di, cj + dj
                        if 0 <= ni < binary.shape[0] and 0 <= nj < binary.shape[1]:
                            if binary[ni, nj] == 1 and not visited[ni, nj]:
                                visited[ni, nj] = True
                                queue.append((ni, nj))
                # Filter tiny regions (noise)
                if region_size > 10:
                    count += 1
    return count


def main():
    parser = create_parser("Benchmark CRAFT text detection")
    args = parser.parse_args()

    input_tensor = _preprocess(IMAGE_PATH)

    def load_fn():
        model_path = hf_hub_download(repo_id=HF_REPO, filename=ONNX_FILENAME)
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(model_path, opts)

    def infer_fn(session):
        input_name = session.get_inputs()[0].name
        return session.run(None, {input_name: input_tensor})

    result = run_benchmark(
        model_name="CRAFT",
        inference4j_model_id=INFERENCE4J_MODEL_ID,
        task_type="text-detection",
        load_fn=load_fn,
        infer_fn=infer_fn,
        input_description="text.jpg",
        warmup=args.warmup,
        runs=args.runs,
        device="cpu",
        framework="onnxruntime",
    )

    # Verification
    model_path = hf_hub_download(repo_id=HF_REPO, filename=ONNX_FILENAME)
    session = ort.InferenceSession(model_path)
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: input_tensor})
    # CRAFT outputs [score_map, link_map], score_map shape: (1, H/2, W/2, 1)
    score_map = outputs[0].squeeze()
    if score_map.ndim == 3:
        score_map = score_map[:, :, 0]
    num_regions = _count_text_regions(score_map)
    passed = num_regions >= 1
    print(f"\n  Verification: detected {num_regions} text region(s), "
          f"expected >= 1 -> {'PASS' if passed else 'FAIL'}")

    finish(result, args)


if __name__ == "__main__":
    main()
