"""
Benchmark GPT-2 text generation with onnxruntime on the ONNX file inference4j runs.

Same steps as inference4j's OnnxTextGenerator.gpt2(): byte-level BPE from vocab.json and merges.txt, prompt prefill
into the KV cache, greedy decoding of GPT2_MAX_NEW_TOKENS tokens (or until EOS); see generation_common.py.

Usage:
  python benchmarks/bench_gpt2_ort.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import ORT_FRAMEWORK
from benchmarks.generation_common import DecoderOnlyOrt, run_generation
from benchmarks.inputs import GPT2_MAX_NEW_TOKENS, GPT2_PROMPT

REPO = "inference4j/gpt2"

if __name__ == "__main__":
    run_generation(
        model_name="GPT-2", repo=REPO, task_type="text-generation",
        load_fn=lambda: DecoderOnlyOrt(REPO, GPT2_MAX_NEW_TOKENS),
        generate_fn=lambda model: model.generate(GPT2_PROMPT),
        input_description=f"6-token prompt, greedy, {GPT2_MAX_NEW_TOKENS} new tokens; timed: tokenization, "
                          "prefill, decoding with KV cache, detokenization",
        framework=ORT_FRAMEWORK)
