"""COCO mAP for each detector on the val2017 subset, via the official COCOeval.

Pairs with benchmark_backends.py: together they give the accuracy-vs-speed trade-off that decides which detector to
run on a webcam.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from pycocotools.coco import COCO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from webcam_detection.coco_eval import detections_for, evaluate  # noqa: E402
from webcam_detection.models import REGISTRY, available, load  # noqa: E402

COCO_DIR = ROOT / "data" / "coco"


def main(models, device, n) -> None:
    ann_file = COCO_DIR / "annotations" / f"instances_val2017_subset{n}.json"
    if not ann_file.exists():
        raise SystemExit(f"missing {ann_file}; run scripts/download_coco_subset.py --n {n} first")
    dev = device if available(device) else "cpu"
    coco = COCO(str(ann_file))
    res = {"device": dev, "n_images": len(coco.getImgIds()), "models": {}}
    for mk in models:
        model, tfm, _ = load(mk, dev)
        t0 = time.time()
        dets = detections_for(model, tfm, coco, COCO_DIR / "val2017", dev)
        metrics = evaluate(ann_file, dets)
        res["models"][mk] = {"label": REGISTRY[mk].label, "seconds": round(time.time() - t0, 1), **metrics}
        print(mk, {k: round(v, 3) for k, v in metrics.items()}, flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "map.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["ssdlite", "fasterrcnn"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n", type=int, default=500)
    a = ap.parse_args()
    main(a.models, a.device, a.n)
