"""
Benchmark ms-marco-MiniLM-L-6-v2 cross-encoder reranking with onnxruntime on the ONNX file inference4j runs.

Same steps as inference4j's MiniLMSearchReranker: pair tokenization (Hugging Face fast tokenizer built from the
model's vocab.txt), inference, sigmoid of the logit.

Usage:
  python benchmarks/bench_reranker_ort.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import ORT_FRAMEWORK, create_parser, finish, inference4j_model_file, ort_session, run_benchmark

import numpy as np
from transformers import BertTokenizerFast

REPO = "inference4j/ms-marco-MiniLM-L-6-v2"
QUERY = "What is the capital of France?"
DOCUMENT = "Paris is the capital and most populous city of France."


def load():
    tokenizer = BertTokenizerFast(vocab_file=str(inference4j_model_file(REPO, "vocab.txt")), do_lower_case=True)
    session = ort_session(inference4j_model_file(REPO, "model.onnx"))
    return tokenizer, session


def score(bundle, query, document):
    tokenizer, session = bundle
    enc = tokenizer(query, document, truncation="only_second", max_length=512, return_tensors="np")
    inputs = {name: enc[name].astype(np.int64) for name in ("input_ids", "attention_mask", "token_type_ids")}
    logit = session.run(None, inputs)[0][0, 0]
    return float(1.0 / (1.0 + np.exp(-logit)))


def main():
    parser = create_parser("Benchmark ms-marco-MiniLM-L-6-v2 with onnxruntime")
    args = parser.parse_args()

    result = run_benchmark(
        model_name="ms-marco-MiniLM-L-6-v2",
        inference4j_model_id=REPO,
        task_type="cross-encoder-reranking",
        load_fn=load,
        infer_fn=lambda bundle: score(bundle, QUERY, DOCUMENT),
        input_description="query + document pair; timed: tokenization, inference, sigmoid",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        framework=ORT_FRAMEWORK,
    )

    value = score(load(), QUERY, DOCUMENT)
    print(f"\n  Verification: score={value:.4f}, expected>0.5 -> {'PASS' if value > 0.5 else 'FAIL'}")
    finish(result, args)


if __name__ == "__main__":
    main()
