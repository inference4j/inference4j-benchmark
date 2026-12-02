"""
Benchmark EfficientNet-Lite4 image classification using timm (tf_efficientnet_lite4, PyTorch).

Baseline for comparing against inference4j's EfficientNetClassifier. timm's pretrained configuration uses
380x380 input; the benchmark runs it at 224x224, the input size of the ONNX file inference4j runs, so both
sides do the same amount of compute.

Usage:
  python benchmarks/bench_efficientnet.py
  python benchmarks/bench_efficientnet.py --runs 10
  python benchmarks/bench_efficientnet.py --json
"""

import sys
import json
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import create_parser, run_benchmark, finish, pin_torch_threads

import timm
import torch
from PIL import Image
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform

MODEL_NAME = "tf_efficientnet_lite4"
INPUT_SIZE = (3, 224, 224)
INFERENCE4J_MODEL_ID = "inference4j/efficientnet-lite4"
FIXTURES_DIR = Path(__file__).resolve().parent.parent.parent / "fixtures"
IMAGE_PATH = FIXTURES_DIR / "cat.jpg"

# ImageNet cat class indices (tabby, tiger cat, Persian, Siamese, Egyptian cat)
CAT_CLASS_INDICES = set(range(281, 286))

IMAGENET_LABELS_URL = (
    "https://storage.googleapis.com/download.tensorflow.org/data/imagenet_class_index.json"
)


def _load_imagenet_labels():
    """Download and parse ImageNet class index to a dict of {index: label}."""
    with urllib.request.urlopen(IMAGENET_LABELS_URL) as response:
        class_index = json.loads(response.read().decode())
    return {int(k): v[1] for k, v in class_index.items()}


def main():
    parser = create_parser("Benchmark EfficientNet-Lite4 image classification with timm")
    args = parser.parse_args()
    pin_torch_threads()

    image = Image.open(IMAGE_PATH).convert("RGB")

    def load_fn():
        model = timm.create_model(MODEL_NAME, pretrained=True)
        model.eval()
        data_config = resolve_data_config({"input_size": INPUT_SIZE}, pretrained_cfg=model.pretrained_cfg)
        transform = create_transform(**data_config)
        return {"model": model, "transform": transform}

    def infer_fn(bundle):
        tensor = bundle["transform"](image).unsqueeze(0)
        with torch.no_grad():
            return bundle["model"](tensor)

    result = run_benchmark(
        model_name=MODEL_NAME,
        inference4j_model_id=INFERENCE4J_MODEL_ID,
        task_type="image-classification",
        load_fn=load_fn,
        infer_fn=infer_fn,
        input_description="cat.jpg (decoded), 224x224 (timm default 380x380); timed: timm transform "
                          "(resize, center crop, normalize) and inference; JPEG decoding excluded",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        device="cpu",
        framework="timm",
    )

    # Verification
    bundle = load_fn()
    tensor = bundle["transform"](image).unsqueeze(0)
    with torch.no_grad():
        logits = bundle["model"](tensor)
    top_idx = int(logits.argmax(dim=1).item())
    passed = top_idx in CAT_CLASS_INDICES

    labels = _load_imagenet_labels()
    top_label = labels.get(top_idx, f"unknown({top_idx})")
    print(f"\n  Verification: top_class={top_label} (index={top_idx}), "
          f"expected cat range {sorted(CAT_CLASS_INDICES)} -> {'PASS' if passed else 'FAIL'}")

    finish(result, args)


if __name__ == "__main__":
    main()
