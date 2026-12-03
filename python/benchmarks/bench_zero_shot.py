"""
Benchmark DeBERTa-v3-base zero-shot classification with the transformers zero-shot-classification pipeline.

Baseline for comparing against inference4j's DebertaZeroShotClassifier (same template, single-label).

Usage:
  python benchmarks/bench_zero_shot.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import create_parser, finish, pin_torch_threads, run_benchmark
from benchmarks.inputs import ZERO_SHOT_LABELS, ZERO_SHOT_TEMPLATE, ZERO_SHOT_TEXT

from transformers import pipeline

MODEL_NAME = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0-c"
INFERENCE4J_MODEL_ID = "inference4j/deberta-v3-base-zeroshot-v2.0-c"


def classify(model):
    return model(ZERO_SHOT_TEXT, candidate_labels=ZERO_SHOT_LABELS, hypothesis_template=ZERO_SHOT_TEMPLATE,
                 multi_label=False)


def main():
    parser = create_parser("Benchmark DeBERTa-v3-base zero-shot classification with transformers")
    args = parser.parse_args()
    pin_torch_threads()

    result = run_benchmark(
        model_name=MODEL_NAME,
        inference4j_model_id=INFERENCE4J_MODEL_ID,
        task_type="zero-shot-classification",
        load_fn=lambda: pipeline("zero-shot-classification", model=MODEL_NAME, device="cpu"),
        infer_fn=classify,
        input_description="13-word sentence, 3 candidate labels; timed: transformers zero-shot-classification "
                          "pipeline call (tokenization, inference, softmax over entailment logits)",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        device="cpu",
        framework="huggingface",
    )

    out = classify(pipeline("zero-shot-classification", model=MODEL_NAME, device="cpu"))
    ranked = list(zip(out["labels"], [round(s, 4) for s in out["scores"]]))
    ok = out["labels"][0] == "technology"
    print(f"\n  Verification: {ranked}, expected top=technology -> {'PASS' if ok else 'FAIL'}")
    finish(result, args)


if __name__ == "__main__":
    main()
