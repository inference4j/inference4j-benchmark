"""
Benchmark Moonshine streaming (tiny or small) speech recognition with Hugging Face transformers (PyTorch).

Baseline for inference4j's MoonshineRecognizer. One call: the processor, generate() with greedy decoding and the
same token budget as inference4j (6.5 tokens per second of audio), batch_decode. transformers runs the whole
clip through the model at once (non-streaming), with float32 weights; inference4j runs Moonshine AI's 8-bit
quantized .ort graphs.

Usage:
  python benchmarks/bench_moonshine.py --size tiny
  python benchmarks/bench_moonshine.py --size small
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import create_parser, finish, pin_torch_threads, run_benchmark
from benchmarks.inputs import SPEECH_16K

import soundfile as sf
import torch
from transformers import AutoProcessor, MoonshineStreamingForConditionalGeneration

MAX_TOKENS_PER_SECOND = 6.5


def main():
    parser = create_parser("Benchmark Moonshine streaming speech recognition with transformers")
    parser.add_argument("--size", choices=["tiny", "small"], default="tiny")
    args = parser.parse_args()
    pin_torch_threads()
    model_name = f"moonshine-ai/moonshine-streaming-{args.size}"
    audio, sr = sf.read(str(SPEECH_16K), dtype="float32")
    assert sr == 16000 and audio.ndim == 1
    max_new_tokens = math.ceil(len(audio) / sr * MAX_TOKENS_PER_SECOND)

    def load():
        return (AutoProcessor.from_pretrained(model_name),
                MoonshineStreamingForConditionalGeneration.from_pretrained(model_name).eval())

    def transcribe(bundle):
        processor, model = bundle
        inputs = processor(audio, sampling_rate=sr, return_tensors="pt")
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1)
        return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

    result = run_benchmark(
        model_name=model_name,
        inference4j_model_id=f"inference4j/moonshine-streaming-{args.size}-en",
        task_type="automatic-speech-recognition",
        load_fn=load,
        infer_fn=transcribe,
        input_description="speech-16k.wav, 11 s, decoded 16 kHz mono samples; timed: processor, generate "
                          f"(greedy, at most {max_new_tokens} new tokens), batch_decode; WAV decoding excluded",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        framework="huggingface",
    )

    text = transcribe(load())
    print(f"\n  Verification: transcription='{text}' -> {'PASS' if text else 'FAIL'}")
    finish(result, args)


if __name__ == "__main__":
    main()
