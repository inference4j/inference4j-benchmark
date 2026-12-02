"""
Benchmark DistilBERT SST-2 text classification with onnxruntime on the ONNX file inference4j runs.

Same steps as inference4j's DistilBertTextClassifier: WordPiece tokenization (Hugging Face fast tokenizer built
from the model's vocab.txt), inference, softmax, labels from config.json.

Usage:
  python benchmarks/bench_text_classify_ort.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import ORT_FRAMEWORK, create_parser, finish, inference4j_model_file, ort_session, run_benchmark

import numpy as np
from transformers import DistilBertTokenizerFast

REPO = "inference4j/distilbert-base-uncased-finetuned-sst-2-english"
INPUT_TEXT = "I love this movie, it was absolutely fantastic!"


def load():
    tokenizer = DistilBertTokenizerFast(vocab_file=str(inference4j_model_file(REPO, "vocab.txt")),
                                        do_lower_case=True)
    session = ort_session(inference4j_model_file(REPO, "model.onnx"))
    config = json.loads(inference4j_model_file(REPO, "config.json").read_text())
    labels = {int(k): v for k, v in config["id2label"].items()}
    return tokenizer, session, labels


def classify(bundle, text):
    tokenizer, session, labels = bundle
    enc = tokenizer(text, truncation=True, max_length=512, return_tensors="np")
    inputs = {"input_ids": enc["input_ids"].astype(np.int64),
              "attention_mask": enc["attention_mask"].astype(np.int64)}
    logits = session.run(None, inputs)[0][0]
    exp = np.exp(logits - logits.max())
    probs = exp / exp.sum()
    order = np.argsort(-probs)
    return [(labels[int(i)], float(probs[i])) for i in order]


def main():
    parser = create_parser("Benchmark DistilBERT SST-2 with onnxruntime")
    args = parser.parse_args()

    result = run_benchmark(
        model_name="DistilBERT SST-2",
        inference4j_model_id=REPO,
        task_type="text-classification",
        load_fn=load,
        infer_fn=lambda bundle: classify(bundle, INPUT_TEXT),
        input_description="8-word sentence; timed: tokenization, inference, softmax",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        framework=ORT_FRAMEWORK,
    )

    label = classify(load(), INPUT_TEXT)[0][0]
    print(f"\n  Verification: label={label}, expected=POSITIVE -> {'PASS' if label == 'POSITIVE' else 'FAIL'}")
    finish(result, args)


if __name__ == "__main__":
    main()
