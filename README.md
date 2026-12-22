# Real-time object detection on an M1: the GPU is not always the answer

Object detection you can point a webcam at, plus an honest benchmark of where it actually runs fastest on an 8 GB
MacBook Air (M1). The headline is counterintuitive: **a lightweight detector runs faster on the CPU than on the
Mac's GPU (MPS), and only the heavy model benefits from the GPU.** So "use the GPU" is the wrong default on Apple
silicon for small models.

All detectors are from torchvision and are **BSD-licensed**, so this repo carries no AGPL obligation (unlike the
common Ultralytics YOLO path).

![Detection speed: CPU vs MPS on an M1](figures/fps_by_backend.svg)

## Speed: CPU vs MPS (Metal)

Per-frame latency at batch size 1 (the webcam case), measured with device synchronisation around every call so the
numbers are real GPU time, not Python dispatch. First frames are discarded as warm-up.

| Detector | CPU FPS | CPU latency (p50 / p95) | MPS FPS | MPS latency (p50 / p95) | Faster on |
|---|---|---|---|---|---|
| SSDlite320 MobileNetV3 | **13.6** | 71 / 81 ms | 10.5 | 94 / 117 ms | **CPU** (+30%) |
| Faster R-CNN ResNet50-FPN | 1.15 | 837 / 1099 ms | **1.48** | 684 / 746 ms | **MPS** (+29%) |

**The fastest backend flips with the model.** For the lightweight SSDlite, the CPU wins: each frame is cheap, and
the cost of shipping it to the GPU and launching Metal kernels outweighs the compute saved, so MPS is 30% slower. For
the heavy Faster R-CNN, there is enough work per frame to amortise that overhead, and MPS is 29% faster than the CPU.
On an 8 GB M1, "put it on the GPU" is the wrong reflex for small models.

## Accuracy: COCO mAP

Scored with the official COCOeval on a fixed subset of COCO val2017.

| Detector | mAP @[.5:.95] | mAP@50 | mAP (small / medium / large) |
|---|---|---|---|
| SSDlite320 MobileNetV3 | 23.8 | 37.5 | 3.0 / 22.9 / 49.0 |
| Faster R-CNN ResNet50-FPN | **43.0** | **65.4** | 31.1 / 44.7 / 52.0 |

Scored on 300 COCO val2017 images.

![COCO mAP by model](figures/map_by_model.svg)

### What the numbers say

1. **Accuracy costs roughly 9x the latency here.** Faster R-CNN nearly doubles SSDlite's mAP (43.0 vs 23.8) but runs
   at 1.5 FPS against SSDlite's 13.6. For a live webcam, SSDlite on the CPU is the usable option; Faster R-CNN is for
   frames you can wait on.
2. **Small objects are where the cheap model collapses.** SSDlite scores 3.0 mAP on small objects against 49.0 on
   large ones. Faster R-CNN's FPN gets small-object mAP to 31.1. If what you are detecting is far from the camera, the
   lightweight model is close to useless and the heavy one is worth the wait.
3. **The subset numbers line up with the published COCO results**, which is the point of scoring with the official
   COCOeval rather than a hand-rolled IoU loop.

## Live webcam demo

```bash
uv sync --extra webcam
uv run python scripts/webcam_demo.py --model ssdlite --device cpu    # fast, lightweight
uv run python scripts/webcam_demo.py --model fasterrcnn --device mps  # accurate
```

The demo draws boxes and labels and an on-screen FPS counter, so the CPU/MPS difference is visible live. A camera is
required, so the demo is not part of the automated benchmark.

## Reproduce the benchmark

```bash
git clone https://github.com/Nipuna-Lakruwan/webcam-detection
cd webcam-detection
uv sync

# COCO val subset for mAP (downloads instances_val2017.json, then N images)
uv run python scripts/download_coco_subset.py --n 500
uv run python scripts/benchmark_backends.py --models ssdlite fasterrcnn --devices cpu mps
uv run python scripts/eval_map.py --models ssdlite fasterrcnn --n 500
uv run python scripts/make_figures.py
```

Detector weights download from the torchvision model zoo on first use. The benchmark falls back to synthetic frames
if no COCO images are present, and records which source it used.

## How it is measured, honestly

- **Batch size 1**, matching a real webcam feed, not a throughput-maximising large batch.
- **Device synchronised** before and after every timed call; MPS work is asynchronous, so without this you measure
  Python, not the GPU.
- **Warm-up frames discarded** (kernel compilation and lazy allocation make the first calls unrepresentative).
- **Hardware:** MacBook Air M1, 8 GB unified memory, macOS 26.6, PyTorch 2.15.

## License

Code under the MIT License. torchvision models and weights are BSD-licensed. COCO images and annotations keep their
own terms (see [cocodataset.org](https://cocodataset.org)).
