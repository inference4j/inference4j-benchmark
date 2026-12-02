"""Pick the fixed COCO val2017 subset for issue #191 and download its images.

The subset is the first N image ids of instances_val2017.json, sorted ascending.

Usage: python coco191/make_subset.py --coco-dir DIR [--n 500] --out-list FILE
"""
import argparse
import json
import urllib.request
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--coco-dir", required=True)
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--out-list", required=True)
    a = p.parse_args()
    coco = Path(a.coco_dir)
    ann = json.loads((coco / "instances_val2017.json").read_text())
    images = sorted(ann["images"], key=lambda im: im["id"])[: a.n]
    img_dir = coco / "val2017"
    img_dir.mkdir(exist_ok=True)
    for im in images:
        dst = img_dir / im["file_name"]
        if not dst.exists():
            urllib.request.urlretrieve(im["coco_url"], dst)
    Path(a.out_list).write_text("".join(f"{im['id']}\t{im['file_name']}\t{im['width']}\t{im['height']}\n"
                                        for im in images))
    ids = {im["id"] for im in images}
    n_ann = sum(1 for x in ann["annotations"] if x["image_id"] in ids and not x["iscrowd"])
    print(f"{len(images)} images, ids {images[0]['id']}..{images[-1]['id']}, {n_ann} non-crowd boxes")


if __name__ == "__main__":
    main()
