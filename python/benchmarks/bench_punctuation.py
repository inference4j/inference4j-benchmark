"""
Benchmark punctuation-fullstop-truecase-english with its original library, punctuators (PunctCapSegModelONNX).

punctuators runs the authors' ONNX export with onnxruntime and SentencePiece; its session is created here with the
shared thread settings (4 intra-op, 1 inter-op, CPU) instead of the library's default.

Usage:
  python benchmarks/bench_punctuation.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import create_parser, finish, ort_session, pin_torch_threads, run_benchmark
from benchmarks.inputs import PUNCTUATION_TEXT

from punctuators.models import PunctCapSegModelONNX
from punctuators.models import punc_cap_seg_model
from punctuators.models.punc_cap_seg_model import PunctCapSegConfigONNX

MODEL_NAME = "1-800-BAD-CODE/punctuation_fullstop_truecase_english"
INFERENCE4J_MODEL_ID = "inference4j/punctuation-fullstop-truecase-english"


class _PinnedOrt:
    """Stands in for the onnxruntime module inside punctuators, so its session gets the shared thread settings."""

    @staticmethod
    def InferenceSession(path, providers=None):  # noqa: N802 (the onnxruntime name)
        return ort_session(Path(path))


def load():
    punc_cap_seg_model.ort = _PinnedOrt
    # The model card's file names (the repository has no sp.model / model.onnx, the library's defaults)
    return PunctCapSegModelONNX(PunctCapSegConfigONNX(hf_repo_id=MODEL_NAME, spe_filename="spe_32k_lc_en.model",
                                                      model_filename="punct_cap_seg_en.onnx"))


def main():
    parser = create_parser("Benchmark punctuation-fullstop-truecase-english with punctuators")
    args = parser.parse_args()
    pin_torch_threads()  # punctuators batches with a torch DataLoader

    result = run_benchmark(
        model_name=MODEL_NAME,
        inference4j_model_id=INFERENCE4J_MODEL_ID,
        task_type="punctuation-restoration",
        load_fn=load,
        infer_fn=lambda model: model.infer([PUNCTUATION_TEXT]),
        input_description="23 lower-case words without punctuation; timed: PunctCapSegModelONNX.infer (dataset "
                          "and tokenization, inference, punctuation, true-casing and sentence splitting)",
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        device="cpu",
        framework="punctuators",
    )

    sentences = load().infer([PUNCTUATION_TEXT])[0]
    ok = len(sentences) >= 2 and sentences[0].startswith("Marie Curie")
    print(f"\n  Verification: {sentences} -> {'PASS' if ok else 'FAIL'}")
    finish(result, args)


if __name__ == "__main__":
    main()
