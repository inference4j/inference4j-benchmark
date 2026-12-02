"""
Benchmark Wav2Vec2 Base 960h speech recognition with onnxruntime on the ONNX file inference4j runs.

Same steps as inference4j's Wav2Vec2Recognizer: zero-mean unit-variance normalization of the 16 kHz samples,
inference, CTC greedy decoding (argmax, collapse repeats, drop blanks) with the model's vocab.json.

Usage:
  python benchmarks/bench_wav2vec2_ort.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import (FIXTURES_DIR, ORT_FRAMEWORK, create_parser, finish, inference4j_model_file, ort_session,
                     run_benchmark)

import numpy as np
import soundfile as sf

REPO = "inference4j/wav2vec2-base-960h"
AUDIO_PATH = FIXTURES_DIR / "speech-16k.wav"
BLANK = 0
WORD_DELIMITER = "|"


def load():
    session = ort_session(inference4j_model_file(REPO, "model.onnx"))
    vocab = json.loads(inference4j_model_file(REPO, "vocab.json").read_text())
    id_to_token = {v: k for k, v in vocab.items()}
    return session, id_to_token


def transcribe(bundle, samples):
    session, id_to_token = bundle
    x = (samples - samples.mean()) / np.sqrt(samples.var() + 1e-7)
    logits = session.run(None, {"input_values": x[None].astype(np.float32)})[0][0]
    ids = logits.argmax(axis=-1)
    keep = np.insert(ids[1:] != ids[:-1], 0, True) & (ids != BLANK)
    tokens = [id_to_token[int(i)] for i in ids[keep]]
    return "".join(" " if t == WORD_DELIMITER else t for t in tokens).strip()


def main():
    parser = create_parser("Benchmark Wav2Vec2 with onnxruntime")
    args = parser.parse_args()
    samples, sr = sf.read(str(AUDIO_PATH), dtype="float32")
    assert sr == 16000 and samples.ndim == 1

    result = run_benchmark(
        model_name="Wav2Vec2 Base 960h",
        inference4j_model_id=REPO,
        task_type="automatic-speech-recognition",
        load_fn=load,
        infer_fn=lambda bundle: transcribe(bundle, samples),
        input_description="speech-16k.wav, 11 s, decoded 16 kHz mono samples; timed: normalization, inference, "
                          "CTC greedy decoding; WAV decoding excluded",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        framework=ORT_FRAMEWORK,
    )

    text = transcribe(load(), samples)
    print(f"\n  Verification: transcription='{text}' -> {'PASS' if text else 'FAIL'}")
    finish(result, args)


if __name__ == "__main__":
    main()
