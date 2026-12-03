"""GLiNER benchmarks shared by the small and PII models: the onnxruntime pipeline and the gliner-package run.

The onnxruntime pipeline repeats inference4j's GlinerEntityRecognizer (itself a port of the gliner package's
markerV0 processing): whitespace word splitting, a prompt of <<ENT>> + label tokens per label and <<SEP>>, each
word tokenized on its own with its first subtoken marked in words_mask, every span of up to max_width words,
sigmoid of the span logits, threshold, then greedy flat-NER decoding (best first, no overlaps).
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import (ORT_FRAMEWORK, create_parser, finish, inference4j_model_file, ort_session, pin_torch_threads,
                     run_benchmark)
from benchmarks.inputs import GLINER_THRESHOLD

import numpy as np

WORDS = re.compile(r"\w+(?:[-_]\w+)*|\S")


class GlinerOrt:
    def __init__(self, repo: str):
        from tokenizers import Tokenizer
        self.tokenizer = Tokenizer.from_file(str(inference4j_model_file(repo, "tokenizer.json")))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        config = json.loads(inference4j_model_file(repo, "gliner_config.json").read_text())
        assert config["span_mode"] == "markerV0"
        self.max_width = config.get("max_width", 12)
        self.ent = self.tokenizer.token_to_id(config.get("ent_token", "<<ENT>>"))
        self.sep = self.tokenizer.token_to_id(config.get("sep_token", "<<SEP>>"))
        self.cls = self.tokenizer.token_to_id("[CLS]")
        self.eos = self.tokenizer.token_to_id("[SEP]")
        self.session = ort_session(inference4j_model_file(repo, "model.onnx"))

    def recognize(self, text: str, labels: list[str], threshold: float = GLINER_THRESHOLD):
        words = [(m.group(), m.start(), m.end()) for m in WORDS.finditer(text)]
        ids, words_mask = [self.cls], [0]
        for label in self.tokenizer.encode_batch(labels, add_special_tokens=False):
            ids += [self.ent] + label.ids
            words_mask += [0] * (1 + len(label.ids))
        ids.append(self.sep)
        words_mask.append(0)
        for w, enc in enumerate(self.tokenizer.encode_batch([w[0] for w in words], add_special_tokens=False)):
            ids += enc.ids
            words_mask += [w + 1] + [0] * (len(enc.ids) - 1)
        ids.append(self.eos)
        words_mask.append(0)

        n, width = len(words), self.max_width
        starts = np.repeat(np.arange(n), width)
        ends = starts + np.tile(np.arange(width), n)
        logits = self.session.run(["logits"], {
            "input_ids": np.array([ids], dtype=np.int64),
            "attention_mask": np.ones((1, len(ids)), dtype=np.int64),
            "words_mask": np.array([words_mask], dtype=np.int64),
            "text_lengths": np.array([[n]], dtype=np.int64),
            "span_idx": np.stack([starts, ends], axis=1)[None].astype(np.int64),
            "span_mask": (ends < n)[None],
        })[0][0]  # [words, max_width, labels]
        scores = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
        spans = [(s, s + k, c, float(scores[s, k, c])) for s, k, c in zip(*np.nonzero(scores > threshold))
                 if s + k + 1 <= n]  # np.nonzero keeps the (start, width, label) enumeration order

        kept = []
        for span in sorted(spans, key=lambda x: -x[3]):  # stable: ties keep enumeration order
            if not any(not (span[0] > o[1] or o[0] > span[1]) for o in kept):
                kept.append(span)
        kept.sort(key=lambda x: x[0])
        return [(text[words[s][1]:words[e][2]], labels[c], round(p, 4)) for s, e, c, p in kept]


def run_ort(repo: str, name: str, text: str, labels: list[str], description: str) -> None:
    parser = create_parser(f"Benchmark {name} with onnxruntime")
    args = parser.parse_args()
    result = run_benchmark(
        model_name=name,
        inference4j_model_id=repo,
        task_type="named-entity-recognition",
        load_fn=lambda: GlinerOrt(repo),
        infer_fn=lambda model: model.recognize(text, labels),
        input_description=description + "; timed: word splitting, tokenization, inference, sigmoid, "
                                        "greedy span decoding",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        framework=ORT_FRAMEWORK,
    )
    entities = GlinerOrt(repo).recognize(text, labels)
    print(f"\n  Verification: {entities} -> {'PASS' if entities else 'FAIL'}")
    finish(result, args)


def run_gliner(source: str, repo: str, text: str, labels: list[str], description: str) -> None:
    parser = create_parser(f"Benchmark {source} with the gliner package")
    args = parser.parse_args()
    pin_torch_threads()
    from gliner import GLiNER

    def load():
        return GLiNER.from_pretrained(source, map_location="cpu").eval()

    result = run_benchmark(
        model_name=source,
        inference4j_model_id=repo,
        task_type="named-entity-recognition",
        load_fn=load,
        infer_fn=lambda model: model.predict_entities(text, labels, threshold=GLINER_THRESHOLD),
        input_description=description + "; timed: GLiNER.predict_entities (word splitting, tokenization, "
                                        "inference, span decoding)",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        device="cpu",
        framework="gliner",
    )
    entities = [(e["text"], e["label"], round(e["score"], 4))
                for e in load().predict_entities(text, labels, threshold=GLINER_THRESHOLD)]
    print(f"\n  Verification: {entities} -> {'PASS' if entities else 'FAIL'}")
    finish(result, args)
