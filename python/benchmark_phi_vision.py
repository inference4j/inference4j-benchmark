"""
Benchmark Phi-3.5 Vision using HuggingFace transformers.

Baseline for comparing against inference4j's ONNX Runtime approach.

Usage:
  python benchmark_phi_vision.py --image cat.jpg
  python benchmark_phi_vision.py --image cat.jpg --prompt "What colors are in this image?"
  python benchmark_phi_vision.py --image cat.jpg --runs 3
  python benchmark_phi_vision.py --image cat.jpg --max-tokens 512
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor


MODEL_ID = "microsoft/Phi-3.5-vision-instruct"
PROMPT_TEMPLATE = "<|user|>\n<|image_1|>\n{message}\n<|end|>\n<|assistant|>\n"
DEFAULT_PROMPT = "Describe this image."


def load_model():
    """Load Phi-3.5 Vision model and processor."""
    print(f"  Loading model: {MODEL_ID}")
    load_start = time.time()

    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)

    config = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
    config._attn_implementation = "eager"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        config=config,
        trust_remote_code=True,
        torch_dtype=torch.float32,
    ).to("cpu")
    model.eval()

    load_duration = time.time() - load_start
    print(f"  Model loaded in {load_duration:.1f}s")

    return model, processor, load_duration


def generate(model, processor, image_path: str, prompt: str, max_new_tokens: int) -> dict:
    """Run a single generation and return timing results."""
    image = Image.open(image_path).convert("RGB")
    formatted_prompt = PROMPT_TEMPLATE.format(message=prompt)

    inputs = processor(formatted_prompt, [image], return_tensors="pt")
    input_length = inputs["input_ids"].shape[1]

    gen_start = time.time()

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    gen_duration = time.time() - gen_start
    output_tokens = output_ids.shape[1] - input_length

    decoded = processor.batch_decode(
        output_ids[:, input_length:], skip_special_tokens=True
    )[0].strip()

    return {
        "text": decoded,
        "input_tokens": input_length,
        "output_tokens": output_tokens,
        "generation_seconds": round(gen_duration, 2),
        "tokens_per_second": round(output_tokens / gen_duration, 1) if gen_duration > 0 else 0,
    }


def print_result(result: dict, run_label: str = ""):
    """Pretty-print a single generation result."""
    label = f" ({run_label})" if run_label else ""
    print(f"\n  {'─' * 60}")
    print(f"  Result{label}")
    print(f"  {'─' * 60}")
    print(f"  Input tokens:  {result['input_tokens']}")
    print(f"  Output tokens: {result['output_tokens']}")
    print(f"  Generation:    {result['generation_seconds']}s")
    print(f"  Throughput:    {result['tokens_per_second']} tok/s")
    print(f"  {'─' * 60}")
    print(f"  Output:\n")
    for line in result["text"].splitlines():
        print(f"    {line}")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark Phi-3.5 Vision with HuggingFace transformers"
    )
    parser.add_argument(
        "--image", required=True, help="Path to an image file (PNG, JPEG)"
    )
    parser.add_argument(
        "--prompt", default=DEFAULT_PROMPT, help="Prompt to send with the image"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Max new tokens to generate (default: 256)",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Number of generation runs — first run warms up, subsequent measure steady state (default: 1)",
    )
    parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        print(f"Error: image not found: {image_path}", file=sys.stderr)
        sys.exit(1)

    print(f"\nBenchmark: Phi-3.5 Vision (HuggingFace transformers)")
    print(f"Model:     {MODEL_ID}")
    print(f"Image:     {image_path}")
    print(f"Prompt:    {args.prompt}")
    print(f"Max tokens: {args.max_tokens}")
    print(f"Runs:      {args.runs}")
    print()

    model, processor, load_seconds = load_model()

    results = []
    for run in range(args.runs):
        run_label = f"run {run + 1}/{args.runs}" if args.runs > 1 else ""
        if run_label:
            print(f"  {run_label}")

        result = generate(model, processor, str(image_path), args.prompt, args.max_tokens)
        results.append(result)

        if not args.json:
            print_result(result, run_label)

    summary = {
        "model": MODEL_ID,
        "dtype": "float32",
        "device": "cpu",
        "image": str(image_path),
        "prompt": args.prompt,
        "max_tokens": args.max_tokens,
        "load_seconds": round(load_seconds, 2),
        "runs": [
            {
                "run": i + 1,
                "output_tokens": r["output_tokens"],
                "generation_seconds": r["generation_seconds"],
                "tokens_per_second": r["tokens_per_second"],
            }
            for i, r in enumerate(results)
        ],
    }

    if args.runs > 1:
        avg_gen = sum(r["generation_seconds"] for r in results) / args.runs
        avg_tok = sum(r["tokens_per_second"] for r in results) / args.runs
        summary["average_generation_seconds"] = round(avg_gen, 2)
        summary["average_tokens_per_second"] = round(avg_tok, 1)

        if not args.json:
            print(f"  {'═' * 60}")
            print(f"  Average over {args.runs} runs:")
            print(f"    Generation: {avg_gen:.2f}s")
            print(f"    Throughput: {avg_tok:.1f} tok/s")
            print(f"  {'═' * 60}\n")

    if args.json:
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
