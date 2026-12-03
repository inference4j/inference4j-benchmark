"""
Benchmark GLiNER PII base v1.0 named-entity recognition with the gliner package (PyTorch, knowledgator/gliner-pii-base-v1.0).

Baseline for comparing against inference4j's GlinerEntityRecognizer; see gliner_common.py.

Usage:
  python benchmarks/bench_gliner_pii.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from benchmarks.gliner_common import run_gliner
from benchmarks.inputs import PII_LABELS, PII_TEXT

if __name__ == "__main__":
    run_gliner("knowledgator/gliner-pii-base-v1.0", "inference4j/gliner-pii-base-v1.0", PII_TEXT, PII_LABELS, "12-word sentence, 3 labels (person, email, phone number)")
