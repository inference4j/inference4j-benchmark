"""
Benchmark Kitten TTS 2 Nano text-to-speech with the original `kittenml` library.

Baseline for comparing against inference4j's KittenSynthesizer. `KittenTTS(...).generate(text, voice, speed)` with
the default voice (eleanor) at speed 1, on the upstream repository at the revision inference4j mirrors (the same
int8 ONNX graph and voices). kittenml runs the graph with its own onnxruntime dependency, recorded in the result's
metadata; its front end normalizes the text and phonemizes it with misaki.

kittenml's English front end needs spaCy's `en_core_web_sm`, which installs only from GitHub, so this script runs in
a separate, pre-existing environment (Python 3.12, kittenml 0.9.9, onnxruntime 1.32.0) rather than from
requirements.txt.

Usage:
  python benchmarks/bench_kitten.py --variant sentence
  python benchmarks/bench_kitten.py --variant paragraph
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))
from harness import (_THREAD_SETTINGS, INTER_OP_THREADS, INTRA_OP_THREADS, create_parser, finish, pin_torch_threads,
                     run_benchmark)

from inputs import TTS_INPUTS

SOURCE_REPO = "KittenML/kitten-tts-2-nano"
REVISION = "0843ae614780b04e4260c91b601e374c4b81250d"  # the revision inference4j/kitten-tts-2-nano-en mirrors
INFERENCE4J_MODEL_ID = "inference4j/kitten-tts-2-nano-en"
VOICE = "eleanor"
SAMPLE_RATE = 24000


def _pin_ort_threads():
    """kittenml creates its onnxruntime sessions itself: give every session the shared thread settings."""
    import onnxruntime as ort
    original = ort.InferenceSession.__init__

    def init(self, path_or_bytes, sess_options=None, *args, **kwargs):
        options = sess_options or ort.SessionOptions()
        options.intra_op_num_threads = INTRA_OP_THREADS
        options.inter_op_num_threads = INTER_OP_THREADS
        original(self, path_or_bytes, options, *args, **kwargs)

    ort.InferenceSession.__init__ = init
    _THREAD_SETTINGS["ort_intra_op_threads"] = INTRA_OP_THREADS
    _THREAD_SETTINGS["ort_inter_op_threads"] = INTER_OP_THREADS


def load():
    from huggingface_hub import snapshot_download
    from kittenml import KittenTTS
    path = snapshot_download(SOURCE_REPO, revision=REVISION)
    return KittenTTS(path, backend="cpu")


def main():
    parser = create_parser("Benchmark Kitten TTS 2 Nano with kittenml")
    parser.add_argument("--variant", choices=sorted(TTS_INPUTS), default="sentence")
    args = parser.parse_args()
    _pin_ort_threads()
    pin_torch_threads()  # kittenml also imports PyTorch
    text = TTS_INPUTS[args.variant]

    result = run_benchmark(
        model_name=SOURCE_REPO,
        inference4j_model_id=INFERENCE4J_MODEL_ID,
        task_type="text-to-speech",
        load_fn=load,
        infer_fn=lambda tts: tts.generate(text, voice=VOICE, speed=1.0),
        input_description=f"{args.variant}, {len(text)} characters; timed: KittenTTS.generate (text "
                          "normalization, misaki G2P, chunking, inference, post-processing)",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        framework="kittenml",
        variant=args.variant,
    )

    tts = load()
    chunks = tts.phonemize(text, "en")
    audio = tts.generate(text, voice=VOICE, speed=1.0)
    result.output_metrics = {"audio_seconds": round(len(audio) / SAMPLE_RATE, 4), "sample_rate": SAMPLE_RATE,
                             "phonemes": sum(len(c) for c in chunks), "chunks": len(chunks)}
    ok = len(audio) > SAMPLE_RATE * 0.5
    print(f"\n  Verification: {len(chunks)} chunk(s), {len(audio) / SAMPLE_RATE:.2f} s of audio -> "
          f"{'PASS' if ok else 'FAIL'}")
    finish(result, args)


if __name__ == "__main__":
    main()
