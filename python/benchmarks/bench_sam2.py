"""
Benchmark SAM 2.1 Hiera-Tiny promptable segmentation with Hugging Face transformers (PyTorch).

Baseline for inference4j's Sam2Segmenter. One call: Sam2Processor (resize, normalization, point scaling),
Sam2Model forward (image encoder, prompt encoder, mask decoder, three candidate masks), post_process_masks to the
image size, the mask with the highest IoU score.

Usage:
  python benchmarks/bench_sam2.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import create_parser, finish, pin_torch_threads, run_benchmark
from benchmarks.inputs import CAT_IMAGE, SAM2_POINT

import torch
from PIL import Image
from transformers import Sam2Model, Sam2Processor

MODEL_NAME = "facebook/sam2.1-hiera-tiny"
REPO = "inference4j/sam2.1-hiera-tiny"


def load():
    return Sam2Processor.from_pretrained(MODEL_NAME), Sam2Model.from_pretrained(MODEL_NAME).eval()


def run(bundle, image):
    processor, model = bundle
    inputs = processor(images=image, input_points=[[[list(SAM2_POINT)]]], input_labels=[[[1]]],
                       return_tensors="pt")
    with torch.inference_mode():
        outputs = model(**inputs)
    masks = processor.post_process_masks(outputs.pred_masks, inputs["original_sizes"])[0]
    scores = outputs.iou_scores.reshape(-1)
    best = int(torch.argmax(scores))
    return masks.reshape(-1, *masks.shape[-2:])[best], float(scores[best])


def main():
    parser = create_parser("Benchmark SAM 2.1 Hiera-Tiny with transformers")
    args = parser.parse_args()
    pin_torch_threads()
    image = Image.open(CAT_IMAGE).convert("RGB")
    image.load()

    result = run_benchmark(
        model_name=MODEL_NAME,
        inference4j_model_id=REPO,
        task_type="promptable-segmentation",
        load_fn=load,
        infer_fn=lambda bundle: run(bundle, image),
        input_description="cat.jpg 320x320 (decoded) + one foreground point (160, 160); timed: Sam2Processor, "
                          "Sam2Model forward (image encoder, prompt encoder, mask decoder), post_process_masks, "
                          "best mask; JPEG decoding excluded",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        framework="huggingface",
    )

    mask, score = run(load(), image)
    area = int(mask.sum())
    print(f"  mask area={area} px ({area / mask.numel():.1%}), iou score={score:.4f}")
    print(f"\n  Verification: non-empty mask -> {'PASS' if area > 0 else 'FAIL'}")
    finish(result, args)


if __name__ == "__main__":
    main()
