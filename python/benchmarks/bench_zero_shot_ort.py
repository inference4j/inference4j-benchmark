"""
Benchmark DeBERTa-v3-base zero-shot classification with onnxruntime on the ONNX file inference4j runs.

Same steps as inference4j's DebertaZeroShotClassifier: tokenizer.json (Unigram), one (text, hypothesis) pair per
label with the template "This text is about {}.", all pairs in one batch padded to the longest, softmax over the
labels' entailment logits (single-label).

Usage:
  python benchmarks/bench_zero_shot_ort.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import ORT_FRAMEWORK, create_parser, finish, inference4j_model_file, ort_session, run_benchmark
from benchmarks.inputs import ZERO_SHOT_LABELS, ZERO_SHOT_TEMPLATE, ZERO_SHOT_TEXT

import numpy as np
from tokenizers import Tokenizer

REPO = "inference4j/deberta-v3-base-zeroshot-v2.0-c"


def load():
    tokenizer = Tokenizer.from_file(str(inference4j_model_file(REPO, "tokenizer.json")))
    config = json.loads(inference4j_model_file(REPO, "config.json").read_text())
    entailment = next(int(i) for i, label in config["id2label"].items() if label.lower() == "entailment")
    session = ort_session(inference4j_model_file(REPO, "model.onnx"))
    return tokenizer, session, entailment, config.get("pad_token_id", 0)


def classify(bundle, text, labels):
    tokenizer, session, entailment, pad = bundle
    pairs = tokenizer.encode_batch([(text, ZERO_SHOT_TEMPLATE.replace("{}", label)) for label in labels])
    longest = max(len(p.ids) for p in pairs)
    input_ids = np.full((len(pairs), longest), pad, dtype=np.int64)
    attention_mask = np.zeros((len(pairs), longest), dtype=np.int64)
    for i, p in enumerate(pairs):
        input_ids[i, :len(p.ids)] = p.ids
        attention_mask[i, :len(p.ids)] = 1
    logits = session.run(None, {"input_ids": input_ids, "attention_mask": attention_mask})[0]
    entail = logits[:, entailment].astype(np.float64)
    exp = np.exp(entail - entail.max())
    scores = exp / exp.sum()
    order = np.argsort(-scores)
    return [(labels[i], float(scores[i])) for i in order]


def main():
    parser = create_parser("Benchmark DeBERTa-v3-base zero-shot classification with onnxruntime")
    args = parser.parse_args()

    result = run_benchmark(
        model_name="DeBERTa-v3-base zero-shot v2.0-c",
        inference4j_model_id=REPO,
        task_type="zero-shot-classification",
        load_fn=load,
        infer_fn=lambda bundle: classify(bundle, ZERO_SHOT_TEXT, ZERO_SHOT_LABELS),
        input_description="13-word sentence, 3 candidate labels; timed: tokenization of 3 pairs, one batched "
                          "inference, softmax over entailment logits",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        framework=ORT_FRAMEWORK,
    )

    ranked = classify(load(), ZERO_SHOT_TEXT, ZERO_SHOT_LABELS)
    ok = ranked[0][0] == "technology"
    print(f"\n  Verification: {ranked}, expected top=technology -> {'PASS' if ok else 'FAIL'}")
    finish(result, args)


if __name__ == "__main__":
    main()
