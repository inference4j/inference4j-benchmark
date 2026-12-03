"""
Benchmark Kokoro 82M v1.0 text-to-speech with the original `kokoro` library (PyTorch).

Baseline for comparing against inference4j's KokoroSynthesizer. `KPipeline(lang_code="a")` (American English,
misaki G2P, no espeak-ng fallback) with the default voice af_heart at speed 1; the timed call phonemizes, chunks and synthesizes the whole
text, and joins the audio of every chunk. The PyTorch model is the fp32 original; inference4j and the onnxruntime
script run the int8-quantized ONNX export.

Usage:
  python benchmarks/bench_kokoro.py --variant sentence
  python benchmarks/bench_kokoro.py --variant paragraph --runs 10
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))
from harness import create_parser, finish, pin_torch_threads, run_benchmark

import numpy as np
from inputs import TTS_INPUTS

REPO_ID = "hexgrad/Kokoro-82M"
INFERENCE4J_MODEL_ID = "inference4j/kokoro-82m-v1.0"
VOICE = "af_heart"
SAMPLE_RATE = 24000


def _no_espeak(*args, **kwargs):
    raise RuntimeError("espeak-ng fallback disabled for the benchmark")


def load():
    import kokoro.pipeline
    from kokoro import KPipeline
    # The espeak-ng out-of-vocabulary fallback exits the process on macOS (espeakng-loader cannot find its data);
    # KPipeline then runs misaki without a fallback, as the onnxruntime script does. The inputs have no OOV words.
    kokoro.pipeline.espeak.EspeakFallback = _no_espeak
    pipeline = KPipeline(lang_code="a", repo_id=REPO_ID, device="cpu")
    pipeline.load_voice(VOICE)
    return pipeline


def synthesize(pipeline, text):
    parts = [r.audio.numpy() for r in pipeline(text, voice=VOICE, speed=1) if r.audio is not None]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def main():
    parser = create_parser("Benchmark Kokoro 82M with the kokoro library")
    parser.add_argument("--variant", choices=sorted(TTS_INPUTS), default="sentence")
    args = parser.parse_args()
    pin_torch_threads()
    text = TTS_INPUTS[args.variant]

    import torch
    with torch.inference_mode():
        result = run_benchmark(
            model_name=REPO_ID,
            inference4j_model_id=INFERENCE4J_MODEL_ID,
            task_type="text-to-speech",
            load_fn=load,
            infer_fn=lambda pipeline: synthesize(pipeline, text),
            input_description=f"{args.variant}, {len(text)} characters; timed: KPipeline call (misaki G2P, "
                              "chunking, PyTorch inference), chunks joined",
            warmup=args.warmup,
            warmup_seconds=args.warmup_seconds,
            runs=args.runs,
            framework="kokoro",
            variant=args.variant,
        )

        pipeline = load()
        results = list(pipeline(text, voice=VOICE, speed=1))
        audio = synthesize(pipeline, text)
    result.output_metrics = {"audio_seconds": round(len(audio) / SAMPLE_RATE, 4), "sample_rate": SAMPLE_RATE,
                             "phonemes": sum(len(r.phonemes) for r in results), "chunks": len(results)}
    ok = len(audio) > SAMPLE_RATE * 0.5
    print(f"\n  Verification: {len(results)} chunk(s), {len(audio) / SAMPLE_RATE:.2f} s of audio -> "
          f"{'PASS' if ok else 'FAIL'}")
    finish(result, args)


if __name__ == "__main__":
    main()
