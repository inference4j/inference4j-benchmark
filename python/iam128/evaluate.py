"""Accuracy of the line recognizers on the IAM subset, and agreement of inference4j with transformers.

Reads `lines.json` (the transcriptions), the Java results (`<preset>_inference4j.json`, written by
`./gradlew runRecognizers`) and, for the TrOCR presets, the transformers references (`reference-<preset>.json`,
written by `ref_trocr.py`). Prints one JSON object and, with `--summary`, writes it to a file; the summary holds
numbers only, no line of IAM.

Character and word error rate: edit distance to the transcription over its length, summed over the lines (jiwer).
`cer_ignoring_spaces` removes all spaces from both sides first. IAM transcribes punctuation as separate words
("start ."), which TrOCR learned and a recognizer trained elsewhere does not follow, so only that figure compares
the PP-OCRv6 recognizers fairly.

Usage: python iam128/evaluate.py --lines-dir DIR --java-dir DIR [--reference-dir DIR] [--summary FILE]
"""
import argparse
import json
from pathlib import Path

import jiwer


def error_rates(truth, read):
    def unspaced(texts):
        return ["".join(text.split()) for text in texts]

    return {
        "cer": round(100 * jiwer.cer(truth, read), 2),
        "cer_ignoring_spaces": round(100 * jiwer.cer(unspaced(truth), unspaced(read)), 2),
        "wer": round(100 * jiwer.wer(truth, read), 2),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lines-dir", required=True)
    p.add_argument("--java-dir", required=True)
    p.add_argument("--reference-dir")
    p.add_argument("--summary")
    a = p.parse_args()
    lines = json.loads((Path(a.lines_dir) / "lines.json").read_text())
    truth = {line["index"]: line["text"] for line in lines}
    reference_dir = Path(a.reference_dir or a.lines_dir)

    summary = {"dataset": "Teklia/IAM-line, test split, seeded sample (iam128/make_subset.py)",
               "lines": len(lines), "line_indices": sorted(truth), "recognizers": {}}
    for java_file in sorted(Path(a.java_dir).glob("*_inference4j.json")):
        preset = java_file.name[: -len("_inference4j.json")]
        java = json.loads(java_file.read_text())
        order = [row["index"] for row in java]
        result = {"inference4j": error_rates([truth[i] for i in order], [row["text"] for row in java])}
        reference_file = reference_dir / f"reference-{preset}.json"
        if reference_file.exists():
            reference = json.loads(reference_file.read_text())
            rows = reference["lines"]
            assert [row["index"] for row in rows] == order
            same = [j["text"] == r["text"] for j, r in zip(java, rows)]
            result["transformers"] = error_rates([truth[i] for i in order], [row["text"] for row in rows])
            result["reference"] = reference["reference"]
            result["identical_texts"] = f"{sum(same)}/{len(same)}"
            result["lines_with_different_text"] = [i for i, s in zip(order, same) if not s]
            result["max_abs_confidence_diff"] = max(
                (abs(j["confidence"] - r["confidence"]) for j, r, s in zip(java, rows, same) if s), default=None)
        summary["recognizers"][preset] = result
    text = json.dumps(summary, indent=1)
    print(text)
    if a.summary:
        Path(a.summary).write_text(text + "\n")


if __name__ == "__main__":
    main()
