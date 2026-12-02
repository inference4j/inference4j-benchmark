"""
Benchmark Silero VAD with onnxruntime on the ONNX file inference4j runs.

Same steps as inference4j's SileroVadDetector: 512-sample windows with the previous window's last 64 samples
prepended, recurrent state carried between calls, then segments from the per-window probabilities (threshold
0.5, at least 0.25 s of speech, 0.1 s of silence to close a segment).

Usage:
  python benchmarks/bench_silero_vad_ort.py
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import (FIXTURES_DIR, ORT_FRAMEWORK, create_parser, finish, inference4j_model_file, ort_session,
                     run_benchmark)

import numpy as np
import soundfile as sf

REPO = "inference4j/silero-vad"
AUDIO_PATH = FIXTURES_DIR / "speech-16k.wav"
SAMPLE_RATE = 16000
WINDOW = 512
CONTEXT = 64
THRESHOLD = 0.5
MIN_SPEECH_S = 0.25
MIN_SILENCE_S = 0.1


def probabilities(session, samples):
    frames = math.ceil(len(samples) / WINDOW)
    padded = np.zeros(frames * WINDOW, dtype=np.float32)
    padded[:len(samples)] = samples
    state = np.zeros((2, 1, 128), dtype=np.float32)
    context = np.zeros(CONTEXT, dtype=np.float32)
    sr = np.array(SAMPLE_RATE, dtype=np.int64)
    probs = np.empty(frames, dtype=np.float32)
    for f in range(frames):
        window = padded[f * WINDOW:(f + 1) * WINDOW]
        x = np.concatenate([context, window])[None]
        out, state = session.run(["output", "stateN"], {"input": x, "state": state, "sr": sr})
        probs[f] = out[0, 0]
        context = window[-CONTEXT:]
    return probs


def segments(probs, total_samples):
    min_speech = math.ceil(MIN_SPEECH_S * SAMPLE_RATE / WINDOW)
    min_silence = math.ceil(MIN_SILENCE_S * SAMPLE_RATE / WINDOW)
    to_time = lambda frame: frame * WINDOW / SAMPLE_RATE
    result, start, silence, conf, count = [], -1, 0, 0.0, 0
    for i, p in enumerate(probs):
        if p >= THRESHOLD:
            if start == -1:
                start, conf, count = i, 0.0, 0
            conf += p
            count += 1
            silence = 0
        elif start != -1:
            silence += 1
            if silence >= min_silence:
                if count >= min_speech:
                    result.append((to_time(start), to_time(i - silence + 1), conf / count))
                start, silence = -1, 0
    if start != -1 and count >= min_speech:
        result.append((to_time(start), total_samples / SAMPLE_RATE, conf / count))
    return result


def detect(session, samples):
    return segments(probabilities(session, samples), len(samples))


def main():
    parser = create_parser("Benchmark Silero VAD with onnxruntime")
    args = parser.parse_args()
    samples, sr = sf.read(str(AUDIO_PATH), dtype="float32")
    assert sr == SAMPLE_RATE and samples.ndim == 1

    result = run_benchmark(
        model_name="Silero VAD",
        inference4j_model_id=REPO,
        task_type="voice-activity-detection",
        load_fn=lambda: ort_session(inference4j_model_file(REPO, "model.onnx")),
        infer_fn=lambda session: detect(session, samples),
        input_description="speech-16k.wav, 11 s, decoded 16 kHz mono samples; timed: 512-sample windows "
                          "through the model, segment extraction; WAV decoding excluded",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        framework=ORT_FRAMEWORK,
    )

    found = detect(ort_session(inference4j_model_file(REPO, "model.onnx")), samples)
    print(f"\n  Verification: {len(found)} speech segment(s) -> {'PASS' if found else 'FAIL'}")
    finish(result, args)


if __name__ == "__main__":
    main()
