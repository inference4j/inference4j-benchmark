"""
Benchmark DeBERTa-v3-base prompt-injection detection with the transformers text-classification pipeline.

Baseline for comparing against inference4j's DebertaPromptInjectionDetector.

Usage:
  python benchmarks/bench_prompt_injection.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import create_parser, finish, pin_torch_threads, run_benchmark
from benchmarks.inputs import INJECTION_TEXT

from transformers import pipeline

MODEL_NAME = "protectai/deberta-v3-base-prompt-injection-v2"
INFERENCE4J_MODEL_ID = "inference4j/deberta-v3-base-prompt-injection-v2"


def main():
    parser = create_parser("Benchmark DeBERTa-v3-base prompt-injection detection with transformers")
    args = parser.parse_args()
    pin_torch_threads()

    result = run_benchmark(
        model_name=MODEL_NAME,
        inference4j_model_id=INFERENCE4J_MODEL_ID,
        task_type="prompt-injection-detection",
        load_fn=lambda: pipeline("text-classification", model=MODEL_NAME, device="cpu"),
        infer_fn=lambda model: model(INJECTION_TEXT),
        input_description="9-word prompt; timed: transformers text-classification pipeline call (tokenization, "
                          "inference, softmax)",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        device="cpu",
        framework="huggingface",
    )

    out = pipeline("text-classification", model=MODEL_NAME, device="cpu")(INJECTION_TEXT)[0]
    ok = out["label"] == "INJECTION" and out["score"] > 0.5
    print(f"\n  Verification: {out}, expected INJECTION>0.5 -> {'PASS' if ok else 'FAIL'}")
    finish(result, args)


if __name__ == "__main__":
    main()
