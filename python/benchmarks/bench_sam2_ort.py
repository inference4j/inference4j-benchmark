"""
Benchmark SAM 2.1 Hiera-Tiny promptable segmentation with onnxruntime on the ONNX files inference4j runs.

Same steps as inference4j's Sam2Segmenter, encode(image) then segment(features, one foreground point): Pillow
bilinear resize to 1024x1024, ImageNet normalization, vision encoder, the point scaled to 1024x1024, prompt
encoder and mask decoder, the mask with the highest IoU score resized (bilinear, half-pixel centers) to
1024x1024 and then to the image size, thresholded at 0.

Usage:
  python benchmarks/bench_sam2_ort.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import ORT_FRAMEWORK, create_parser, finish, inference4j_model_file, ort_session, run_benchmark
from benchmarks.inputs import CAT_IMAGE, SAM2_POINT

import cv2
import numpy as np
from PIL import Image

REPO = "inference4j/sam2.1-hiera-tiny"
SIZE = 1024
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
EMBEDDINGS = ["image_embeddings.0", "image_embeddings.1", "image_embeddings.2"]


def load():
    return (ort_session(inference4j_model_file(REPO, "vision_encoder.onnx")),
            ort_session(inference4j_model_file(REPO, "prompt_encoder_mask_decoder.onnx")))


def encode(encoder, image):
    resized = np.asarray(image.resize((SIZE, SIZE), Image.BILINEAR), dtype=np.float32) / 255.0
    pixels = ((resized - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
    outputs = encoder.run(EMBEDDINGS, {"pixel_values": pixels})
    return dict(zip(EMBEDDINGS, outputs)), image.width, image.height


def segment(decoder, features, point):
    embeddings, width, height = features
    points = np.array([[[[point[0] * SIZE / width, point[1] * SIZE / height]]]], dtype=np.float32)
    labels = np.ones((1, 1, 1), dtype=np.int64)
    boxes = np.zeros((1, 0, 4), dtype=np.float32)
    scores, masks = decoder.run(["iou_scores", "pred_masks"], {
        **embeddings, "input_points": points, "input_labels": labels, "input_boxes": boxes})
    scores = scores.reshape(-1)
    best = int(np.argmax(scores))
    logits = masks.reshape(-1, masks.shape[-2], masks.shape[-1])[best]
    model = cv2.resize(logits, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    full = cv2.resize(model, (width, height), interpolation=cv2.INTER_LINEAR)
    return full > 0, float(scores[best])


def run(sessions, image):
    encoder, decoder = sessions
    return segment(decoder, encode(encoder, image), SAM2_POINT)


def main():
    parser = create_parser("Benchmark SAM 2.1 Hiera-Tiny with onnxruntime")
    args = parser.parse_args()
    image = Image.open(CAT_IMAGE).convert("RGB")
    image.load()

    result = run_benchmark(
        model_name="SAM 2.1 Hiera-Tiny",
        inference4j_model_id=REPO,
        task_type="promptable-segmentation",
        load_fn=load,
        infer_fn=lambda sessions: run(sessions, image),
        input_description="cat.jpg 320x320 (decoded) + one foreground point (160, 160); timed: resize to "
                          "1024x1024, normalization, image encoder, prompt encoder and mask decoder, best mask "
                          "resized to 320x320; JPEG decoding excluded",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        framework=ORT_FRAMEWORK,
    )

    mask, score = run(load(), image)
    area = int(mask.sum())
    print(f"  mask area={area} px ({area / mask.size:.1%}), iou score={score:.4f}")
    print(f"\n  Verification: non-empty mask -> {'PASS' if area > 0 else 'FAIL'}")
    finish(result, args)


if __name__ == "__main__":
    main()
