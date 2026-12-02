"""
Benchmark Silero VAD (Voice Activity Detection) using torch.hub.

Baseline for comparing against inference4j's SileroVadDetector.

Usage:
  python benchmarks/bench_silero_vad.py
  python benchmarks/bench_silero_vad.py --runs 10
  python benchmarks/bench_silero_vad.py --json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import create_parser, run_benchmark, finish, pin_torch_threads

import numpy as np
import soundfile as sf
import torch

INFERENCE4J_MODEL_ID = "inference4j/silero-vad"
FIXTURES_DIR = Path(__file__).resolve().parent.parent.parent / "fixtures"
AUDIO_PATH = FIXTURES_DIR / "speech-16k.wav"


def _load_audio_tensor(path, target_sr=16000):
    """Load audio file as a torch tensor, resampled to target sample rate."""
    data, sr = sf.read(str(path), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != target_sr:
        duration = len(data) / sr
        target_len = int(duration * target_sr)
        indices = np.linspace(0, len(data) - 1, target_len)
        data = np.interp(indices, np.arange(len(data)), data).astype(np.float32)
    return torch.from_numpy(data)


def main():
    parser = create_parser("Benchmark Silero VAD voice activity detection")
    args = parser.parse_args()
    pin_torch_threads()

    audio_tensor = _load_audio_tensor(AUDIO_PATH)

    def load_fn():
        model, utils = torch.hub.load("snakers4/silero-vad", "silero_vad")
        get_speech_timestamps = utils[0]
        return {"model": model, "get_speech_timestamps": get_speech_timestamps}

    def infer_fn(bundle):
        return bundle["get_speech_timestamps"](
            audio_tensor, bundle["model"], sampling_rate=16000
        )

    result = run_benchmark(
        model_name="silero-vad",
        inference4j_model_id=INFERENCE4J_MODEL_ID,
        task_type="voice-activity-detection",
        load_fn=load_fn,
        infer_fn=infer_fn,
        input_description="speech-16k.wav, 11 s, decoded 16 kHz mono samples; timed: "
                          "get_speech_timestamps (PyTorch JIT model, 512-sample windows, segments); "
                          "WAV decoding excluded",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        device="cpu",
        framework="silero",
    )

    # Verification
    model, utils = torch.hub.load("snakers4/silero-vad", "silero_vad")
    get_speech_timestamps = utils[0]
    timestamps = get_speech_timestamps(audio_tensor, model, sampling_rate=16000)
    passed = len(timestamps) > 0
    print(f"\n  Verification: speech_segments={len(timestamps)}, "
          f"expected >= 1 -> {'PASS' if passed else 'FAIL'}")

    finish(result, args)


if __name__ == "__main__":
    main()
