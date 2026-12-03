"""
Benchmark punctuation-fullstop-truecase-english with onnxruntime on the ONNX file inference4j runs.

Same steps as inference4j's PunctCapSegModel: normalization (lower-case, punctuation other than apostrophes
dropped), SentencePiece pieces from tokenizer.json with BOS/EOS, one inference, then punctuation, acronyms,
true-casing (16 characters per token) and sentence splitting from the four prediction heads.

Usage:
  python benchmarks/bench_punctuation_ort.py
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import ORT_FRAMEWORK, create_parser, finish, inference4j_model_file, ort_session, run_benchmark
from benchmarks.inputs import PUNCTUATION_TEXT

import numpy as np
from tokenizers import Tokenizer

REPO = "inference4j/punctuation-fullstop-truecase-english"
BOS, EOS = 1, 2
ACRONYM = 1
POST_PUNCTUATION = ["", "", ".", ",", "?"]
CAP_CHARS = 16
MAX_PIECES = 256 - 2
PUNCT = re.compile(r"[^\w\s']")


def load():
    tokenizer = Tokenizer.from_file(str(inference4j_model_file(REPO, "tokenizer.json")))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    pieces = [tokenizer.id_to_token(i).replace("▁", " ") for i in range(tokenizer.get_vocab_size())]
    return tokenizer, pieces, ort_session(inference4j_model_file(REPO, "model.onnx"))


def normalize(text):
    return re.sub(r"\s+", " ", PUNCT.sub("", text).strip()).lower()


def punctuate(bundle, text):
    tokenizer, pieces, session = bundle
    ids = [BOS] + tokenizer.encode(normalize(text), add_special_tokens=False).ids[:MAX_PIECES] + [EOS]
    outputs = dict(zip([o.name for o in session.get_outputs()],
                       session.run(None, {"input_ids": np.array([ids], dtype=np.int64)})))
    post, caps, seg = outputs["post_preds"][0], outputs["cap_preds"][0], outputs["seg_preds"][0]

    sentences, sentence = [], []
    for t in range(1, len(ids) - 1):
        token = pieces[ids[t]]
        for c, ch in enumerate(token):
            sentence.append(ch.upper() if c < CAP_CHARS and caps[t, c] else ch)
            if post[t] == ACRONYM and ch != " ":
                sentence.append(".")
        if post[t] < len(POST_PUNCTUATION):
            sentence.append(POST_PUNCTUATION[post[t]])
        if seg[t]:
            s = "".join(sentence).strip()
            if s:
                sentences.append(s)
            sentence = []
    s = "".join(sentence).strip()
    if s:
        sentences.append(s)
    return sentences


def main():
    parser = create_parser("Benchmark punctuation-fullstop-truecase-english with onnxruntime")
    args = parser.parse_args()

    result = run_benchmark(
        model_name="punctuation-fullstop-truecase-english",
        inference4j_model_id=REPO,
        task_type="punctuation-restoration",
        load_fn=load,
        infer_fn=lambda bundle: punctuate(bundle, PUNCTUATION_TEXT),
        input_description="23 lower-case words without punctuation; timed: normalization, tokenization, "
                          "inference, punctuation, true-casing and sentence splitting",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        framework=ORT_FRAMEWORK,
    )

    sentences = punctuate(load(), PUNCTUATION_TEXT)
    ok = len(sentences) >= 2 and sentences[0].startswith("Marie Curie")
    print(f"\n  Verification: {sentences} -> {'PASS' if ok else 'FAIL'}")
    finish(result, args)


if __name__ == "__main__":
    main()
