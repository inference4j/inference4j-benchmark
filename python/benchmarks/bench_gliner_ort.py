"""
Benchmark GLiNER small v2.1 named-entity recognition with onnxruntime on the ONNX file inference4j runs.

Same steps as inference4j's GlinerEntityRecognizer, see gliner_common.py.

Usage:
  python benchmarks/bench_gliner_ort.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from benchmarks.gliner_common import run_ort
from benchmarks.inputs import NER_LABELS, NER_TEXT

if __name__ == "__main__":
    run_ort("inference4j/gliner-small-v2.1", "GLiNER small v2.1", NER_TEXT, NER_LABELS, "17-word sentence, 3 labels (person, organization, location)")
