"""
Benchmark cross-encoder reranking using sentence-transformers (ms-marco-MiniLM-L-6-v2).

Baseline for comparing against inference4j's MiniLMSearchReranker.

Usage:
  python benchmarks/bench_reranker.py
  python benchmarks/bench_reranker.py --runs 10
  python benchmarks/bench_reranker.py --json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import create_parser, run_benchmark, finish, pin_torch_threads

from sentence_transformers import CrossEncoder

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
INFERENCE4J_MODEL_ID = "inference4j/ms-marco-MiniLM-L-6-v2"
QUERY = "What is the capital of France?"
DOCUMENT = "Paris is the capital and most populous city of France."


def main():
    parser = create_parser("Benchmark cross-encoder reranking with ms-marco-MiniLM-L-6-v2")
    args = parser.parse_args()
    pin_torch_threads()

    def load_fn():
        return CrossEncoder(MODEL_NAME, device="cpu")

    def infer_fn(model):
        return model.predict([(QUERY, DOCUMENT)])

    result = run_benchmark(
        model_name=MODEL_NAME,
        inference4j_model_id=INFERENCE4J_MODEL_ID,
        task_type="cross-encoder-reranking",
        load_fn=load_fn,
        infer_fn=infer_fn,
        input_description="query + document pair; timed: CrossEncoder.predict (tokenization, "
                          "inference; returns the raw logit)",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        device="cpu",
        framework="sentence-transformers",
    )

    # Verification
    model = CrossEncoder(MODEL_NAME, device="cpu")
    scores = model.predict([(QUERY, DOCUMENT)])
    score = float(scores[0])
    passed = score > 0.5
    print(f"\n  Verification: score={score:.4f}, expected>0.5 -> {'PASS' if passed else 'FAIL'}")

    finish(result, args)


if __name__ == "__main__":
    main()
