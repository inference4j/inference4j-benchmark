"""
Benchmark Flan-T5-small summarization with onnxruntime on the ONNX files inference4j runs.

Same steps as inference4j's FlanT5TextGenerator.summarize: "summarize: " prefix, tokenizer.json (Unigram) plus EOS,
encoder once, greedy decoding with the KV cache until EOS; see generation_common.py.

Usage:
  python benchmarks/bench_flan_t5_ort.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import ORT_FRAMEWORK
from benchmarks.generation_common import EncoderDecoderOrt, run_generation
from benchmarks.inputs import SUMMARIZATION_TEXT

REPO = "inference4j/flan-t5-small"

if __name__ == "__main__":
    run_generation(
        model_name="flan-t5-small", repo=REPO, task_type="summarization",
        load_fn=lambda: EncoderDecoderOrt(REPO),
        generate_fn=lambda model: model.generate("summarize: " + SUMMARIZATION_TEXT),
        input_description="4-sentence paragraph (51 words) with the \"summarize: \" prefix; timed: tokenization, "
                          "encoder, greedy decoding with KV cache until EOS, detokenization",
        framework=ORT_FRAMEWORK)
