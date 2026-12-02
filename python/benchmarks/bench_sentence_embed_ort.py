"""
Benchmark all-MiniLM-L6-v2 sentence embeddings with onnxruntime on the ONNX file inference4j runs.

Same steps as inference4j's SentenceTransformerEmbedder: WordPiece tokenization (Hugging Face fast tokenizer
built from the model's vocab.txt), inference, mean pooling over the attention mask, L2 normalization.

Usage:
  python benchmarks/bench_sentence_embed_ort.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import ORT_FRAMEWORK, create_parser, finish, inference4j_model_file, ort_session, run_benchmark

import numpy as np
from transformers import BertTokenizerFast

REPO = "inference4j/all-MiniLM-L6-v2"
INPUT_TEXT = "The quick brown fox jumps over the lazy dog nearby."


def load():
    tokenizer = BertTokenizerFast(vocab_file=str(inference4j_model_file(REPO, "vocab.txt")), do_lower_case=True)
    session = ort_session(inference4j_model_file(REPO, "model.onnx"))
    return tokenizer, session


def encode(bundle, text):
    tokenizer, session = bundle
    enc = tokenizer(text, truncation=True, max_length=512, return_tensors="np")
    inputs = {"input_ids": enc["input_ids"].astype(np.int64),
              "attention_mask": enc["attention_mask"].astype(np.int64),
              "token_type_ids": enc["token_type_ids"].astype(np.int64)}
    hidden = session.run(None, inputs)[0]                      # [1, seq, 384]
    mask = inputs["attention_mask"][..., None].astype(np.float32)
    pooled = (hidden * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
    pooled = pooled[0]
    return pooled / np.linalg.norm(pooled)


def main():
    parser = create_parser("Benchmark all-MiniLM-L6-v2 with onnxruntime")
    args = parser.parse_args()

    result = run_benchmark(
        model_name="all-MiniLM-L6-v2",
        inference4j_model_id=REPO,
        task_type="sentence-embeddings",
        load_fn=load,
        infer_fn=lambda bundle: encode(bundle, INPUT_TEXT),
        input_description="10-word sentence; timed: tokenization, inference, mean pooling, L2 normalization",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        framework=ORT_FRAMEWORK,
    )

    embedding = encode(load(), INPUT_TEXT)
    passed = embedding.shape == (384,)
    print(f"\n  Verification: shape={embedding.shape}, expected=(384,) -> {'PASS' if passed else 'FAIL'}")
    finish(result, args)


if __name__ == "__main__":
    main()
