"""
Benchmark text classification using HuggingFace transformers (DistilBERT SST-2).

Baseline for comparing against inference4j's DistilBertTextClassifier.

Usage:
  python benchmarks/bench_text_classify.py
  python benchmarks/bench_text_classify.py --runs 10
  python benchmarks/bench_text_classify.py --json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import create_parser, run_benchmark, finish, pin_torch_threads

from transformers import pipeline

MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
INFERENCE4J_MODEL_ID = "inference4j/distilbert-base-uncased-finetuned-sst-2-english"
INPUT_TEXT = "I love this movie, it was absolutely fantastic!"


def main():
    parser = create_parser("Benchmark text classification with DistilBERT SST-2")
    args = parser.parse_args()
    pin_torch_threads()

    def load_fn():
        return pipeline("text-classification", model=MODEL_NAME, device="cpu")

    def infer_fn(model):
        return model(INPUT_TEXT)

    result = run_benchmark(
        model_name=MODEL_NAME,
        inference4j_model_id=INFERENCE4J_MODEL_ID,
        task_type="text-classification",
        load_fn=load_fn,
        infer_fn=infer_fn,
        input_description="8-word sentence; timed: transformers pipeline call (tokenization, "
                          "inference, softmax)",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        device="cpu",
        framework="huggingface",
    )

    # Verification
    classifier = pipeline("text-classification", model=MODEL_NAME, device="cpu")
    output = classifier(INPUT_TEXT)
    label = output[0]["label"]
    passed = label == "POSITIVE"
    print(f"\n  Verification: label={label}, expected=POSITIVE -> {'PASS' if passed else 'FAIL'}")

    finish(result, args)


if __name__ == "__main__":
    main()
