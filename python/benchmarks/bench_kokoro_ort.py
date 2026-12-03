"""
Benchmark Kokoro 82M v1.0 text-to-speech with onnxruntime on the ONNX file and voice pack inference4j runs.

Same steps as inference4j's KokoroSynthesizer (default voice and speed): phonemes, chunking, input ids, style row, one
graph run per chunk, waveform post-processing (see _style_speech_ort.py). The phonemizer is misaki's English G2P,
the front end inference4j's EnglishPhonemizer ports; its phonemes can differ from the Java port's in a few words.

Usage:
  python benchmarks/bench_kokoro_ort.py --variant sentence
  python benchmarks/bench_kokoro_ort.py --variant paragraph
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))
from harness import ORT_FRAMEWORK, create_parser, finish, run_benchmark

from _style_speech_ort import StyleSpeechOrt, kokoro_config
from inputs import TTS_INPUTS

REPO = "inference4j/kokoro-82m-v1.0"


def main():
    parser = create_parser("Benchmark Kokoro 82M v1.0 with onnxruntime")
    parser.add_argument("--variant", choices=sorted(TTS_INPUTS), default="sentence")
    args = parser.parse_args()
    text = TTS_INPUTS[args.variant]

    result = run_benchmark(
        model_name="Kokoro 82M v1.0",
        inference4j_model_id=REPO,
        task_type="text-to-speech",
        load_fn=lambda: StyleSpeechOrt(REPO, kokoro_config),
        infer_fn=lambda model: model.synthesize(text),
        input_description=f"{args.variant}, {len(text)} characters; timed: misaki G2P, chunking, inference, "
                          "waveform post-processing",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        framework=ORT_FRAMEWORK,
        variant=args.variant,
    )

    model = StyleSpeechOrt(REPO, kokoro_config)
    chunks = model.chunks(text)
    audio = model.synthesize(text)
    rate = model.config.sample_rate
    result.output_metrics = {"audio_seconds": round(len(audio) / rate, 4), "sample_rate": rate,
                             "phonemes": sum(len(c) for c in chunks), "chunks": len(chunks)}
    ok = len(audio) > rate * 0.5
    print(f"\n  Verification: {len(chunks)} chunk(s), {len(audio) / rate:.2f} s of audio -> {'PASS' if ok else 'FAIL'}")
    finish(result, args)


if __name__ == "__main__":
    main()
