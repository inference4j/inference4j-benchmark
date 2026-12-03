"""
Benchmark Marian opus-mt-en-de translation with transformers (Helsinki-NLP/opus-mt-en-de, greedy, num_beams=1).

Baseline for comparing against inference4j's MarianTranslator (greedy).

Usage:
  python benchmarks/bench_marian.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from benchmarks.generation_common import hf_seq2seq, run_generation
from benchmarks.inputs import TRANSLATION_TEXT

SOURCE = "Helsinki-NLP/opus-mt-en-de"

if __name__ == "__main__":
    load, generate = hf_seq2seq(SOURCE)
    run_generation(
        model_name=SOURCE, repo="inference4j/opus-mt-en-de", task_type="translation",
        load_fn=load, generate_fn=lambda bundle: generate(bundle, TRANSLATION_TEXT),
        input_description="15-word English sentence to German; timed: tokenization, generate() with greedy "
                          "decoding (num_beams=1, KV cache) until EOS, detokenization",
        framework="huggingface", pin_torch=True)
