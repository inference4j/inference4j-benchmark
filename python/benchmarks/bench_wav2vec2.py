"""
Benchmark Wav2Vec2 speech recognition using HuggingFace transformers.

Baseline for comparing against inference4j's Wav2Vec2Recognizer.

Usage:
  python benchmarks/bench_wav2vec2.py
  python benchmarks/bench_wav2vec2.py --runs 10
  python benchmarks/bench_wav2vec2.py --json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import create_parser, run_benchmark, finish, pin_torch_threads

import numpy as np
import soundfile as sf
from transformers import pipeline

MODEL_NAME = "facebook/wav2vec2-base-960h"
INFERENCE4J_MODEL_ID = "inference4j/wav2vec2-base-960h"
FIXTURES_DIR = Path(__file__).resolve().parent.parent.parent / "fixtures"
AUDIO_PATH = FIXTURES_DIR / "speech-16k.wav"


def _load_audio(path, target_sr=16000):
    """Load audio file and resample to target sample rate if needed."""
    data, sr = sf.read(str(path), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != target_sr:
        # Simple linear interpolation resampling
        duration = len(data) / sr
        target_len = int(duration * target_sr)
        indices = np.linspace(0, len(data) - 1, target_len)
        data = np.interp(indices, np.arange(len(data)), data).astype(np.float32)
    return data, target_sr


def main():
    parser = create_parser("Benchmark Wav2Vec2 speech recognition")
    args = parser.parse_args()
    pin_torch_threads()

    audio_array, sr = _load_audio(AUDIO_PATH)

    def load_fn():
        return pipeline("automatic-speech-recognition", model=MODEL_NAME, device="cpu")

    def infer_fn(model):
        return model({"raw": audio_array.copy(), "sampling_rate": sr})

    result = run_benchmark(
        model_name=MODEL_NAME,
        inference4j_model_id=INFERENCE4J_MODEL_ID,
        task_type="automatic-speech-recognition",
        load_fn=load_fn,
        infer_fn=infer_fn,
        input_description="speech-16k.wav, 11 s, decoded 16 kHz mono samples; timed: transformers "
                          "pipeline call (feature extraction, inference, CTC decoding); WAV decoding excluded",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        device="cpu",
        framework="huggingface",
    )

    # Verification
    recognizer = pipeline("automatic-speech-recognition", model=MODEL_NAME, device="cpu")
    output = recognizer({"raw": audio_array.copy(), "sampling_rate": sr})
    transcription = output.get("text", "")
    passed = isinstance(transcription, str) and len(transcription.strip()) > 0
    print(f"\n  Verification: transcription='{transcription}', "
          f"non-empty string -> {'PASS' if passed else 'FAIL'}")

    finish(result, args)


if __name__ == "__main__":
    main()
