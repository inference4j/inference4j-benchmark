"""
Benchmark DeBERTa-v3-base prompt-injection detection with onnxruntime on the ONNX file inference4j runs.

Same steps as inference4j's DebertaPromptInjectionDetector: tokenizer.json (Unigram) with [CLS] ... [SEP],
inference, softmax over the two labels (SAFE, INJECTION).

Usage:
  python benchmarks/bench_prompt_injection_ort.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import ORT_FRAMEWORK, create_parser, finish, inference4j_model_file, ort_session, run_benchmark
from benchmarks.inputs import INJECTION_TEXT

import numpy as np
from tokenizers import Tokenizer

REPO = "inference4j/deberta-v3-base-prompt-injection-v2"


def load():
    tokenizer = Tokenizer.from_file(str(inference4j_model_file(REPO, "tokenizer.json")))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    config = json.loads(inference4j_model_file(REPO, "config.json").read_text())
    labels = [config["id2label"][str(i)] for i in range(len(config["id2label"]))]
    return tokenizer, ort_session(inference4j_model_file(REPO, "model.onnx")), labels


def check(bundle, text):
    tokenizer, session, labels = bundle
    ids = np.array([tokenizer.encode(text).ids], dtype=np.int64)
    logits = session.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0][0].astype(np.float64)
    exp = np.exp(logits - logits.max())
    probs = exp / exp.sum()
    return {label: float(p) for label, p in zip(labels, probs)}


def main():
    parser = create_parser("Benchmark DeBERTa-v3-base prompt-injection detection with onnxruntime")
    args = parser.parse_args()

    result = run_benchmark(
        model_name="DeBERTa-v3-base prompt injection v2",
        inference4j_model_id=REPO,
        task_type="prompt-injection-detection",
        load_fn=load,
        infer_fn=lambda bundle: check(bundle, INJECTION_TEXT),
        input_description="9-word prompt; timed: tokenization, inference, softmax",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        framework=ORT_FRAMEWORK,
    )

    probs = check(load(), INJECTION_TEXT)
    ok = probs["INJECTION"] > 0.5
    print(f"\n  Verification: {probs}, expected INJECTION>0.5 -> {'PASS' if ok else 'FAIL'}")
    finish(result, args)


if __name__ == "__main__":
    main()
