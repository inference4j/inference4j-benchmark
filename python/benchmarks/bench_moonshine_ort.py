"""
Benchmark Moonshine streaming (tiny or small) speech recognition with onnxruntime on the .ort files inference4j
runs.

Same steps as inference4j's MoonshineRecognizer.transcribe(float[], 16000): the frontend graph on every whole
1280-sample chunk in one run (its state starts empty; the trailing partial chunk is dropped, as in inference4j),
the encoder on all feature frames, the adapter, the cross-attention cache from the memory, then greedy decoding
from BOS with the self-attention cache until EOS or 6.5 tokens per second of audio, and the tokenizer's decode.
The frontend weights and both caches stay in onnxruntime memory (OrtValue), as inference4j keeps them native.

Usage:
  python benchmarks/bench_moonshine_ort.py --size tiny
  python benchmarks/bench_moonshine_ort.py --size small
"""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import ORT_FRAMEWORK, create_parser, finish, inference4j_model_file, ort_session, run_benchmark
from benchmarks.inputs import SPEECH_16K

import numpy as np
import onnxruntime as ort
import soundfile as sf
from tokenizers import Tokenizer

CHUNK = 1280
MAX_TOKENS_PER_SECOND = 6.5
MAX_TOKENS = 256
FILES = ["frontend.model.ort", "encoder.ort", "adapter.ort", "cross_kv.ort", "decoder_kv.ort"]


def ov(array):
    return ort.OrtValue.ortvalue_from_numpy(array)


class Moonshine:
    def __init__(self, repo):
        self.config = json.loads(inference4j_model_file(repo, "streaming_config.json").read_text())
        weights = ort_session(inference4j_model_file(repo, "frontend.weights.ort"))
        names = [o.name for o in weights.get_outputs()]
        self.weights = dict(zip(names, weights.run_with_ort_values(names, {})))
        self.weights_session = weights
        (self.frontend, self.encoder, self.adapter, self.cross_kv,
         self.decoder) = [ort_session(inference4j_model_file(repo, f)) for f in FILES]
        self.tokenizer = Tokenizer.from_file(str(inference4j_model_file(repo, "tokenizer.json")))

    def transcribe(self, samples):
        c = self.config
        whole = len(samples) // CHUNK * CHUNK
        features = self.frontend.run_with_ort_values(["features"], {
            "audio_chunk": ov(np.ascontiguousarray(samples[None, :whole])),
            "sample_buffer": ov(np.zeros((1, 79), np.float32)),
            "sample_len": ov(np.zeros(1, np.int64)),
            "conv1_buffer": ov(np.zeros((1, c["d_model_frontend"], 4), np.float32)),
            "conv2_buffer": ov(np.zeros((1, c["c1"], 4), np.float32)),
            "frame_count": ov(np.zeros(1, np.int64)),
            **self.weights,
        })[0].numpy()
        encoded = self.encoder.run(None, {"features": features})[0]
        memory = self.adapter.run(None, {"encoded": encoded, "pos_offset": np.zeros(1, np.int64)})[0]
        k_cross, v_cross = self.cross_kv.run_with_ort_values(["k_cross", "v_cross"], {"memory": ov(memory)})
        empty = np.zeros((c["depth"], 1, c["nheads"], 0, c["head_dim"]), np.float32)
        k_self, v_self = ov(empty), ov(empty)
        budget = min(math.ceil(len(samples) / 16000 * MAX_TOKENS_PER_SECOND), MAX_TOKENS)
        tokens, token = [], c["bos_id"]
        while True:
            logits, k_self, v_self = self.decoder.run_with_ort_values(
                ["logits", "out_k_self", "out_v_self"],
                {"token": ov(np.array([[token]], np.int64)), "k_self": k_self, "v_self": v_self,
                 "out_k_cross": k_cross, "out_v_cross": v_cross})
            token = int(np.argmax(logits.numpy()[0, -1]))
            if token == c["eos_id"] or len(tokens) >= budget:
                break
            tokens.append(token)
        return self.tokenizer.decode(tokens).strip()


def main():
    parser = create_parser("Benchmark Moonshine streaming speech recognition with onnxruntime")
    parser.add_argument("--size", choices=["tiny", "small"], default="tiny")
    args = parser.parse_args()
    repo = f"inference4j/moonshine-streaming-{args.size}-en"
    audio, sr = sf.read(str(SPEECH_16K), dtype="float32")
    assert sr == 16000 and audio.ndim == 1

    result = run_benchmark(
        model_name=f"Moonshine streaming {args.size}",
        inference4j_model_id=repo,
        task_type="automatic-speech-recognition",
        load_fn=lambda: Moonshine(repo),
        infer_fn=lambda model: model.transcribe(audio),
        input_description="speech-16k.wav, 11 s, decoded 16 kHz mono samples; timed: frontend, encoder, adapter, "
                          "cross-attention cache, greedy decoding with self-attention cache, detokenization; "
                          "WAV decoding excluded",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        framework=ORT_FRAMEWORK,
    )

    text = Moonshine(repo).transcribe(audio)
    print(f"\n  Verification: transcription='{text}' -> {'PASS' if text else 'FAIL'}")
    finish(result, args)


if __name__ == "__main__":
    main()
