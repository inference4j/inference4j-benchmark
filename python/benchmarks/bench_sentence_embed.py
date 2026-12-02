"""
Benchmark sentence embeddings using sentence-transformers (all-MiniLM-L6-v2).

Baseline for comparing against inference4j's SentenceTransformerEmbedder.

Usage:
  python benchmarks/bench_sentence_embed.py
  python benchmarks/bench_sentence_embed.py --runs 10
  python benchmarks/bench_sentence_embed.py --json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import create_parser, run_benchmark, finish

from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"
INFERENCE4J_MODEL_ID = "inference4j/all-MiniLM-L6-v2"
INPUT_TEXT = "This framework generates embeddings for each input sentence"


def main():
    parser = create_parser("Benchmark sentence embeddings with all-MiniLM-L6-v2")
    args = parser.parse_args()

    def load_fn():
        return SentenceTransformer(MODEL_NAME, device="cpu")

    def infer_fn(model):
        return model.encode(INPUT_TEXT)

    result = run_benchmark(
        model_name=MODEL_NAME,
        inference4j_model_id=INFERENCE4J_MODEL_ID,
        task_type="sentence-embeddings",
        load_fn=load_fn,
        infer_fn=infer_fn,
        input_description="Single sentence (10 words)",
        warmup=args.warmup,
        runs=args.runs,
        device="cpu",
        framework="sentence-transformers",
    )

    # Verification
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    embedding = model.encode(INPUT_TEXT)
    shape = embedding.shape
    passed = shape == (384,)
    print(f"\n  Verification: shape={shape}, expected=(384,) -> {'PASS' if passed else 'FAIL'}")

    finish(result, args)


if __name__ == "__main__":
    main()
