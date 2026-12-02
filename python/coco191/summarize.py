"""Join issue #191 latency (Java result JSONs) and AP (evaluate.py output) into one markdown table and JSON.

Usage: python coco191/summarize.py --java-results ../results --ap FILE.jsonl --out-md FILE.md --out-json FILE.json
"""
import argparse
import json
import re
from pathlib import Path

PRESETS = [
    # key, preset, model id, authors' AP
    ("dfine-nano", "DetrDetector.dfineNano()", "inference4j/dfine-nano-coco", 42.8),
    ("dfine-small", "DetrDetector.dfineSmall()", "inference4j/dfine-small-coco", 48.5),
    ("dfine-medium", "DetrDetector.dfineMedium()", "inference4j/dfine-medium-coco", 52.3),
    ("dfine-large", "DetrDetector.dfineLarge()", "inference4j/dfine-large-coco", 54.0),
    ("rtdetr-v2", "DetrDetector.rtDetrV2()", "inference4j/rtdetr-v2-r18vd", 48.1),
    ("yolox-nano", "YoloXDetector.nano()", "inference4j/yolox-nano", 25.8),
    ("yolox-tiny", "YoloXDetector.tiny()", "inference4j/yolox-tiny", 32.8),
    ("yolox-s", "YoloXDetector.s()", "inference4j/yolox-s", 40.5),
    ("picodet-s", "PicoDetDetector.s()", "inference4j/picodet-s", 32.5),
    ("picodet-m", "PicoDetDetector.m()", "inference4j/picodet-m", 37.5),
    ("yolo26n", "Yolo26Detector.builder()", "inference4j/yolo26n", 40.9),
    ("yolov8n", "YoloV8Detector.builder()", "inference4j/yolov8n", 37.3),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--java-results", required=True)
    p.add_argument("--ap", required=True)
    p.add_argument("--out-md", required=True)
    p.add_argument("--out-json", required=True)
    a = p.parse_args()
    ap = {}
    for line in Path(a.ap).read_text().splitlines():
        r = json.loads(line)
        ap[Path(r["file"]).stem] = r
    rows = []
    for key, preset, model_id, authors in PRESETS:
        lat = json.loads((Path(a.java_results) / (model_id.replace("/", "_") + "_inference4j.json")).read_text())
        size = re.search(r"(\d+x\d+) input", lat["input_description"]).group(1)
        j = ap.get(f"{key}_inference4j", {})
        py = ap.get(f"{key}_python-ref", {})
        rows.append({
            "key": key, "preset": preset, "model_id": model_id, "input": size,
            "median_ms": round(lat["statistics"]["median_seconds"] * 1000, 1),
            "p95_ms": round(lat["statistics"]["p95_seconds"] * 1000, 1),
            "ap_inference4j": j.get("ap"), "ap50_inference4j": j.get("ap50"),
            "ap_python_ref": py.get("ap"), "ap50_python_ref": py.get("ap50"),
            "ap_gap": round(j["ap"] - py["ap"], 2) if j and py else None,
            "ap_authors": authors,
        })
    Path(a.out_json).write_text(json.dumps(rows, indent=2) + "\n")
    lines = ["| Preset | Input | Median ms | p95 ms | AP i4j | AP50 i4j | AP Python ref | AP50 Python ref | Gap (AP) |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| `{r['preset']}` | {r['input']} | {r['median_ms']} | {r['p95_ms']} | {r['ap_inference4j']} | "
                     f"{r['ap50_inference4j']} | {r['ap_python_ref']} | {r['ap50_python_ref']} | "
                     f"{r['ap_gap']:+.2f} |")
    Path(a.out_md).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
