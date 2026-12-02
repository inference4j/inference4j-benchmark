"""
Benchmark CLIP ViT-B/32 zero-shot image classification with onnxruntime on the ONNX files inference4j runs.

Same steps as inference4j's ClipClassifier: resize to 224x224 (bicubic), CLIP mean/std normalization, vision
encoder; BPE tokenization padded to 77 tokens (Hugging Face fast tokenizer built from the model's vocab.json and
merges.txt), text encoder; L2 normalization, cosine similarity x 100, softmax. The text_model.onnx export only
accepts batch size 1 (a Reshape to [77, 512] inside the graph), so the three labels go through the text encoder
one at a time, as in inference4j.

Usage:
  python benchmarks/bench_clip_ort.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import (FIXTURES_DIR, ORT_FRAMEWORK, create_parser, finish, inference4j_model_file, ort_session,
                     run_benchmark)

import numpy as np
from PIL import Image
from transformers import CLIPTokenizerFast

REPO = "inference4j/clip-vit-base-patch32"
IMAGE_PATH = FIXTURES_DIR / "cat.jpg"
LABELS = ["a photo of a cat", "a photo of a dog", "a photo of a car"]
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
LOGIT_SCALE = 100.0


def load():
    tokenizer = CLIPTokenizerFast(vocab_file=str(inference4j_model_file(REPO, "vocab.json")),
                                  merges_file=str(inference4j_model_file(REPO, "merges.txt")))
    vision = ort_session(inference4j_model_file(REPO, "vision_model.onnx"))
    text = ort_session(inference4j_model_file(REPO, "text_model.onnx"))
    return tokenizer, vision, text


def l2(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def classify(bundle, image, labels):
    tokenizer, vision, text = bundle
    resized = image.resize((224, 224), Image.BICUBIC)
    pixels = (np.asarray(resized, dtype=np.float32) / 255.0 - MEAN) / STD
    pixels = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])
    image_embedding = l2(vision.run(None, {"pixel_values": pixels})[0][0])

    enc = tokenizer(labels, padding="max_length", max_length=77, truncation=True, return_tensors="np")
    ids, mask = enc["input_ids"].astype(np.int64), enc["attention_mask"].astype(np.int64)
    text_embeddings = l2(np.concatenate([
        text.run(None, {"input_ids": ids[i:i + 1], "attention_mask": mask[i:i + 1]})[0] for i in range(len(labels))]))

    logits = LOGIT_SCALE * text_embeddings @ image_embedding
    exp = np.exp(logits - logits.max())
    probs = exp / exp.sum()
    order = np.argsort(-probs)
    return [(labels[i], float(probs[i])) for i in order]


def main():
    parser = create_parser("Benchmark CLIP ViT-B/32 with onnxruntime")
    args = parser.parse_args()
    image = Image.open(IMAGE_PATH).convert("RGB")

    result = run_benchmark(
        model_name="CLIP ViT-B/32",
        inference4j_model_id=REPO,
        task_type="zero-shot-image-classification",
        load_fn=load,
        infer_fn=lambda bundle: classify(bundle, image, LABELS),
        input_description="cat.jpg (decoded) + 3 candidate labels; timed: preprocessing, image encoder, text "
                          "encoder (3 labels one at a time, padded to 77 tokens), softmax; JPEG decoding excluded",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        framework=ORT_FRAMEWORK,
    )

    top = classify(load(), image, LABELS)[0]
    print(f"\n  Verification: top_label={top[0]} ({top[1]:.3f}), expected 'cat' -> "
          f"{'PASS' if 'cat' in top[0] else 'FAIL'}")
    finish(result, args)


if __name__ == "__main__":
    main()
