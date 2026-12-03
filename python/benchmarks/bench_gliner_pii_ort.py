"""
Benchmark GLiNER PII base v1.0 named-entity recognition with onnxruntime on the ONNX file inference4j runs.

Same steps as inference4j's GlinerEntityRecognizer, see gliner_common.py.

Usage:
  python benchmarks/bench_gliner_pii_ort.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from benchmarks.gliner_common import run_ort
from benchmarks.inputs import PII_LABELS, PII_TEXT

if __name__ == "__main__":
    run_ort("inference4j/gliner-pii-base-v1.0", "GLiNER PII base v1.0", PII_TEXT, PII_LABELS, "12-word sentence, 3 labels (person, email, phone number)")
