"""Reference readings of the IAM subset: Hugging Face transformers on the original TrOCR checkpoints.

`VisionEncoderDecoderModel.generate`, greedy, at most 64 new tokens (the inference4j default), one line at a time,
with the checkpoint's own image processor and tokenizer. Writes `<out>/reference-<checkpoint>.json`: per line the
text, the token ids and the confidence as inference4j defines it (the mean softmax probability of the tokens read).

Usage: python iam128/ref_trocr.py --lines-dir DIR [--out DIR] [checkpoint ...]
"""
import argparse
import json
import time
from pathlib import Path

MAX_NEW_TOKENS = 64
CHECKPOINTS = {
    # checkpoint: revision of microsoft/<checkpoint> the inference4j export was made from
    "trocr-small-handwritten": "b4648cfa171985a6745f37ddd637e98c0da958ac",
    "trocr-base-handwritten": "eaacaf452b06415df8f10bb6fad3a4c11e609406",
    "trocr-small-printed": "04e994ab854b0089d4929f48c2b4dbe2ce78a340",
    "trocr-base-printed": "93450be3f1ed40a930690d951ef3932687cc1892",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lines-dir", required=True)
    p.add_argument("--out")
    p.add_argument("--cpu", action="store_true", help="run on the CPU even when CUDA is available")
    p.add_argument("checkpoints", nargs="*", default=list(CHECKPOINTS))
    a = p.parse_args()
    import torch
    import transformers
    from PIL import Image
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    lines_dir = Path(a.lines_dir)
    out = Path(a.out or a.lines_dir)
    lines = json.loads((lines_dir / "lines.json").read_text())
    device = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    torch.set_num_threads(4)
    for name in a.checkpoints:
        repo, revision = f"microsoft/{name}", CHECKPOINTS[name]
        processor = TrOCRProcessor.from_pretrained(repo, revision=revision, use_fast=False)
        model = VisionEncoderDecoderModel.from_pretrained(repo, revision=revision).eval().to(device)
        eos = model.generation_config.eos_token_id
        results = []
        started = time.perf_counter()
        for line in lines:
            image = Image.open(lines_dir / "lines" / f"{line['index']:04d}.png").convert("RGB")
            pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)
            with torch.no_grad():
                generated = model.generate(pixel_values, max_new_tokens=MAX_NEW_TOKENS, num_beams=1, do_sample=False,
                                           output_scores=True, return_dict_in_generate=True)
            tokens = generated.sequences[0].tolist()[1:]          # without the decoder start token
            if eos in tokens:
                tokens = tokens[:tokens.index(eos)]
            probabilities = [float(torch.softmax(generated.scores[k][0].double(), dim=-1)[token])
                             for k, token in enumerate(tokens)]
            results.append({
                "index": line["index"],
                "tokens": tokens,
                "text": processor.batch_decode(generated.sequences, skip_special_tokens=True,
                                               clean_up_tokenization_spaces=False)[0],
                "confidence": sum(probabilities) / len(probabilities) if probabilities else 0.0,
            })
        (out / f"reference-{name}.json").write_text(json.dumps({
            "model": repo,
            "revision": revision,
            "reference": f"transformers {transformers.__version__} VisionEncoderDecoderModel.generate, fp32, "
                         f"torch {torch.__version__}, {device}; greedy, max_new_tokens={MAX_NEW_TOKENS}",
            "lines": results,
        }, ensure_ascii=False, indent=1))
        print(f"{name}: {len(results)} lines in {time.perf_counter() - started:.0f} s on {device}")
        del model


if __name__ == "__main__":
    main()
