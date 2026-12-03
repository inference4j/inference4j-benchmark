"""
Benchmark Marian opus-mt-en-de translation with onnxruntime on the ONNX files inference4j runs.

Same steps as inference4j's MarianTranslator: tokenizer.json (Unigram) plus EOS, encoder once, greedy decoding with
the KV cache (decoder_model.onnx, then decoder_with_past_model.onnx), stop at EOS; see generation_common.py.

Usage:
  python benchmarks/bench_marian_ort.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import ORT_FRAMEWORK
from benchmarks.generation_common import EncoderDecoderOrt, run_generation
from benchmarks.inputs import TRANSLATION_TEXT

REPO = "inference4j/opus-mt-en-de"

if __name__ == "__main__":
    run_generation(
        model_name="opus-mt-en-de", repo=REPO, task_type="translation",
        load_fn=lambda: EncoderDecoderOrt(REPO),
        generate_fn=lambda model: model.generate(TRANSLATION_TEXT),
        input_description="15-word English sentence to German; timed: tokenization, encoder, greedy decoding "
                          "with KV cache until EOS, detokenization",
        framework=ORT_FRAMEWORK)
