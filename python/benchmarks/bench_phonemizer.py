"""
Benchmark English grapheme-to-phoneme conversion with misaki, the library inference4j's EnglishPhonemizer ports.

Baseline for comparing against `EnglishPhonemizer.phonemize(text)` (model id inference4j/g2p-en-us, which holds the
misaki lexicons and the BART fallback). `misaki.en.G2P(trf=False, british=False, fallback=None)`: spaCy
`en_core_web_sm` tokenization and tagging, lexicon lookup, no out-of-vocabulary fallback (the inputs have no
out-of-vocabulary words). There is no onnxruntime run: the phonemizer is mostly rule and lexicon code, and its ONNX
fallback model does not run on these inputs.

Usage:
  python benchmarks/bench_phonemizer.py --variant sentence
  python benchmarks/bench_phonemizer.py --variant paragraph
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))
from harness import create_parser, finish, run_benchmark

from inputs import TTS_INPUTS

INFERENCE4J_MODEL_ID = "inference4j/g2p-en-us"


def load():
    from misaki import en
    return en.G2P(trf=False, british=False, fallback=None)


def main():
    parser = create_parser("Benchmark misaki English G2P")
    parser.add_argument("--variant", choices=sorted(TTS_INPUTS), default="sentence")
    args = parser.parse_args()
    text = TTS_INPUTS[args.variant]

    result = run_benchmark(
        model_name="misaki en.G2P (en-us)",
        inference4j_model_id=INFERENCE4J_MODEL_ID,
        task_type="grapheme-to-phoneme",
        load_fn=load,
        infer_fn=lambda g2p: g2p(text)[0],
        input_description=f"{args.variant}, {len(text)} characters; timed: G2P call (spaCy tokenization and "
                          "tagging, lexicon lookup), phoneme string",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        framework="misaki",
        variant=args.variant,
    )

    phonemes = load()(text)[0]
    result.output_metrics = {"phonemes": phonemes}
    print(f"\n  Verification: {phonemes!r} -> {'PASS' if phonemes else 'FAIL'}")
    finish(result, args)


if __name__ == "__main__":
    main()
