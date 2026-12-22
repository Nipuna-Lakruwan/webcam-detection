"""Honest latency/throughput measurement for detection models across CPU and MPS.

- Each image is timed individually (batch size 1), the way a webcam feed runs.
- MPS work is asynchronous, so the device is synchronised before and after every timed call. Without that you time
  the Python dispatch, not the GPU.
- The first few frames are discarded as warm-up (kernel compilation, lazy allocation).
"""
import time

import numpy as np
import torch


def _sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def timed_run(model, transform, images, device, warmup=5, repeats=1):
    """images: list of uint8 CxHxW tensors (or any the transform accepts). Returns latencies in ms per inference."""
    tensors = [transform(im).to(device) for im in images]
    lat = []
    with torch.no_grad():
        for i in range(warmup):
            model([tensors[i % len(tensors)]])
        _sync(device)
        for _ in range(repeats):
            for t in tensors:
                _sync(device)
                t0 = time.perf_counter()
                model([t])
                _sync(device)
                lat.append((time.perf_counter() - t0) * 1000.0)
    return np.array(lat)


def summary(lat: np.ndarray) -> dict:
    return {
        "n": int(len(lat)),
        "latency_ms_mean": float(lat.mean()),
        "latency_ms_p50": float(np.percentile(lat, 50)),
        "latency_ms_p95": float(np.percentile(lat, 95)),
        "fps_mean": float(1000.0 / lat.mean()),
    }
