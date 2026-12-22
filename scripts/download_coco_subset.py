"""Download a fixed subset of COCO val2017 images for mAP evaluation (the full 5k set is ~780 MB; a seeded subset
keeps the repo reproducible without that download).

Needs annotations/instances_val2017.json already present (see README). Writes images to data/coco/val2017/.
"""
import argparse
import json
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
COCO = ROOT / "data" / "coco"
IMG_DIR = COCO / "val2017"
URL = "http://images.cocodataset.org/val2017/{file_name}"


def main(n: int) -> None:
    ann = json.loads((COCO / "annotations" / "instances_val2017.json").read_text())
    images = sorted(ann["images"], key=lambda im: im["id"])[:n]
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    ok = 0
    for im in images:
        dst = IMG_DIR / im["file_name"]
        if dst.exists() and dst.stat().st_size > 0:
            ok += 1
            continue
        for attempt in range(8):
            try:
                r = requests.get(URL.format(file_name=im["file_name"]), timeout=60)
                r.raise_for_status()
                dst.write_bytes(r.content)
                ok += 1
                break
            except Exception as e:  # noqa: BLE001
                print("retry", im["file_name"], type(e).__name__)
        if ok % 50 == 0:
            print(f"{ok}/{len(images)}", flush=True)
    # write the subset annotation file so evaluation scores only these images
    ids = {im["id"] for im in images}
    sub = {k: ann[k] for k in ("info", "licenses", "categories")}
    sub["images"] = images
    sub["annotations"] = [a for a in ann["annotations"] if a["image_id"] in ids]
    (COCO / "annotations" / f"instances_val2017_subset{n}.json").write_text(json.dumps(sub))
    print(f"done: {ok}/{len(images)} images, {len(sub['annotations'])} boxes")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    main(ap.parse_args().n)
