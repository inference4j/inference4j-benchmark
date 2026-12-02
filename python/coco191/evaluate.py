"""COCO AP@[.5:.95] and AP50 of detection files on the fixed val2017 subset (pycocotools).

Usage: python coco191/evaluate.py --ann instances_val2017.json --list subset.tsv FILE.json [FILE.json ...]
Prints one JSON line per file: {"file" (base name), "ap", "ap50", "detections"}.
"""
import argparse
import contextlib
import io
import json
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ann", required=True)
    p.add_argument("--list", required=True)
    p.add_argument("files", nargs="+")
    a = p.parse_args()
    ids = [int(line.split("\t")[0]) for line in Path(a.list).read_text().splitlines() if line.strip()]
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(a.ann)
    for f in a.files:
        dets = json.loads(Path(f).read_text())
        with contextlib.redirect_stdout(io.StringIO()):
            dt = gt.loadRes(dets) if dets else None
            if dt is None:
                stats = [0.0, 0.0]
            else:
                ev = COCOeval(gt, dt, "bbox")
                ev.params.imgIds = ids
                ev.params.maxDets = [1, 10, 100]
                ev.evaluate()
                ev.accumulate()
                ev.summarize()
                stats = ev.stats
        print(json.dumps({"file": Path(f).name, "ap": round(100 * stats[0], 2), "ap50": round(100 * stats[1], 2),
                          "detections": len(dets)}))


if __name__ == "__main__":
    main()
