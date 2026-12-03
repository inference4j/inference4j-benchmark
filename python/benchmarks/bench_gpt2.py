"""
Benchmark GPT-2 text generation with transformers (openai-community/gpt2, greedy).

Baseline for comparing against inference4j's OnnxTextGenerator.gpt2() (greedy, GPT2_MAX_NEW_TOKENS new tokens).

Usage:
  python benchmarks/bench_gpt2.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from benchmarks.generation_common import run_generation
from benchmarks.inputs import GPT2_MAX_NEW_TOKENS, GPT2_PROMPT

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SOURCE = "openai-community/gpt2"


def load():
    return AutoTokenizer.from_pretrained(SOURCE), AutoModelForCausalLM.from_pretrained(SOURCE).eval()


def generate(bundle):
    tokenizer, model = bundle
    enc = tokenizer(GPT2_PROMPT, return_tensors="pt")
    with torch.inference_mode():
        out = model.generate(**enc, do_sample=False, num_beams=1, max_new_tokens=GPT2_MAX_NEW_TOKENS,
                             pad_token_id=tokenizer.eos_token_id)
    tokens = out[0, enc["input_ids"].shape[1]:]
    tokens = tokens[tokens != tokenizer.eos_token_id]
    return tokenizer.decode(tokens), enc["input_ids"].shape[1], len(tokens)


if __name__ == "__main__":
    run_generation(
        model_name=SOURCE, repo="inference4j/gpt2", task_type="text-generation",
        load_fn=load, generate_fn=generate,
        input_description=f"6-token prompt, greedy, {GPT2_MAX_NEW_TOKENS} new tokens; timed: tokenization, "
                          "generate() (num_beams=1, KV cache), detokenization",
        framework="huggingface", pin_torch=True)
