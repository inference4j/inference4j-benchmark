"""
Benchmark Flan-T5-small summarization with transformers (google/flan-t5-small, greedy, "summarize: " prefix).

Baseline for comparing against inference4j's FlanT5TextGenerator.summarize (greedy).

Usage:
  python benchmarks/bench_flan_t5.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from benchmarks.generation_common import hf_seq2seq, run_generation
from benchmarks.inputs import SUMMARIZATION_TEXT

SOURCE = "google/flan-t5-small"

if __name__ == "__main__":
    load, generate = hf_seq2seq(SOURCE, prefix="summarize: ")
    run_generation(
        model_name=SOURCE, repo="inference4j/flan-t5-small", task_type="summarization",
        load_fn=load, generate_fn=lambda bundle: generate(bundle, SUMMARIZATION_TEXT),
        input_description="4-sentence paragraph (51 words) with the \"summarize: \" prefix; timed: tokenization, "
                          "generate() with greedy decoding (num_beams=1, KV cache) until EOS, detokenization",
        framework="huggingface", pin_torch=True)
