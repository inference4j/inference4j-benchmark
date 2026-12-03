"""
Benchmark GLiNER small v2.1 named-entity recognition with the gliner package (PyTorch, urchade/gliner_small-v2.1).

Baseline for comparing against inference4j's GlinerEntityRecognizer; see gliner_common.py.

Usage:
  python benchmarks/bench_gliner.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from benchmarks.gliner_common import run_gliner
from benchmarks.inputs import NER_LABELS, NER_TEXT

if __name__ == "__main__":
    run_gliner("urchade/gliner_small-v2.1", "inference4j/gliner-small-v2.1", NER_TEXT, NER_LABELS, "17-word sentence, 3 labels (person, organization, location)")
