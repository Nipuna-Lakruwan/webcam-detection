"""Benchmark each detector on CPU and MPS: per-frame latency (mean, p50, p95) and FPS at batch size 1.

Uses real COCO val images if present, otherwise synthetic 640x480 frames (timing of these models is dominated by
the fixed internal resize, so content barely matters; the source is recorded either way).
"""
import argparse
import json
import platform
from pathlib import Path

import torch
from PIL import Image

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from webcam_detection.benchmark import summary, timed_run  # noqa: E402
from webcam_detection.models import REGISTRY, available, load  # noqa: E402

IMG_DIR = ROOT / "data" / "coco" / "val2017"


def load_images(k: int):
    files = sorted(IMG_DIR.glob("*.jpg"))[:k] if IMG_DIR.exists() else []
    if len(files) >= k:
        return [Image.open(f).convert("RGB") for f in files], "coco_val2017"
    import numpy as np
    rng = np.random.default_rng(0)
    return [Image.fromarray(rng.integers(0, 255, (480, 640, 3), dtype="uint8")) for _ in range(k)], "synthetic_640x480"


def main(models, devices, n_images, repeats) -> None:
    images, src = load_images(n_images)
    res = {"host": platform.platform(), "torch": torch.__version__, "image_source": src,
           "n_images": len(images), "repeats": repeats, "runs": {}}
    for mk in models:
        res["runs"][mk] = {"label": REGISTRY[mk].label, "devices": {}}
        for dev in devices:
            if not available(dev):
                print(f"skip {mk} on {dev}: unavailable", flush=True)
                continue
            model, tfm, _ = load(mk, dev)
            lat = timed_run(model, tfm, images, dev, warmup=5, repeats=repeats)
            res["runs"][mk]["devices"][dev] = summary(lat)
            print(mk, dev, {k: round(v, 2) for k, v in res["runs"][mk]["devices"][dev].items()}, flush=True)
            del model
            if dev == "mps":
                torch.mps.empty_cache()
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "benchmark.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["ssdlite", "fasterrcnn"])
    ap.add_argument("--devices", nargs="+", default=["cpu", "mps"])
    ap.add_argument("--n-images", type=int, default=30)
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    main(a.models, a.devices, a.n_images, a.repeats)
