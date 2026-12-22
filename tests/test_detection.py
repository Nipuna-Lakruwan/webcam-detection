"""Smoke tests for the detection and benchmark code. Run with `uv run pytest` or `python tests/test_detection.py`.

The ssdlite weights (14 MB) are fetched by torchvision on first use; these tests need them cached or network access.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from webcam_detection.benchmark import summary, timed_run  # noqa: E402
from webcam_detection.coco_eval import evaluate  # noqa: E402
from webcam_detection.models import REGISTRY, available, load  # noqa: E402


def _img():
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 255, (240, 320, 3), dtype="uint8"))


def test_registry_specs():
    assert {"ssdlite", "fasterrcnn", "retinanet"} <= set(REGISTRY)
    for spec in REGISTRY.values():
        cats = spec.weights.meta["categories"]
        assert len(cats) >= 90 and "person" in cats


def test_ssdlite_detection_output():
    model, tfm, cats = load("ssdlite", "cpu")
    with torch.no_grad():
        out = model([tfm(_img())])[0]
    assert set(out) >= {"boxes", "labels", "scores"}
    n = out["boxes"].shape[0]
    assert out["boxes"].shape == (n, 4)
    assert out["labels"].shape[0] == n == out["scores"].shape[0]
    if n:
        assert int(out["labels"].max()) < len(cats)


def test_timed_run_and_summary():
    model, tfm, _ = load("ssdlite", "cpu")
    lat = timed_run(model, tfm, [_img(), _img()], "cpu", warmup=1, repeats=1)
    s = summary(lat)
    assert s["n"] == 2
    assert abs(s["fps_mean"] - 1000.0 / s["latency_ms_mean"]) < 1e-6
    assert s["latency_ms_p95"] >= s["latency_ms_p50"]


def test_available():
    assert available("cpu") is True
    assert isinstance(available("mps"), bool)


def test_evaluate_empty_results():
    m = evaluate(ROOT / "nonexistent.json", [])
    assert m["mAP"] == 0.0 and m["mAP50"] == 0.0


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn(); print(f"PASS {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1; print(f"FAIL {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns)-failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
