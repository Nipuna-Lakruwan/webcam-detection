"""Live webcam object detection. Run locally (needs a camera):

    uv run python scripts/webcam_demo.py --model ssdlite --device mps

Press q to quit. Draws boxes and labels, and an on-screen FPS counter so you can feel the CPU/MPS difference.
"""
import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from webcam_detection.models import available, load  # noqa: E402


def main(model_key, device, score_thresh, cam) -> None:
    import cv2  # imported here so the rest of the repo needs no OpenCV
    from PIL import Image

    dev = device if available(device) else "cpu"
    model, transform, categories = load(model_key, dev)
    cap = cv2.VideoCapture(cam)
    if not cap.isOpened():
        raise SystemExit(f"could not open camera {cam}")
    ema = None
    with torch.no_grad():
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            t0 = time.perf_counter()
            out = model([transform(Image.fromarray(rgb)).to(dev)])[0]
            dt = time.perf_counter() - t0
            ema = dt if ema is None else 0.9 * ema + 0.1 * dt
            for b, l, s in zip(out["boxes"], out["labels"], out["scores"]):
                if s < score_thresh:
                    continue
                x1, y1, x2, y2 = [int(v) for v in b.tolist()]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
                cv2.putText(frame, f"{categories[int(l)]} {s:.2f}", (x1, max(y1 - 6, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1, cv2.LINE_AA)
            cv2.putText(frame, f"{model_key} on {dev}  {1/ema:.1f} FPS", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.imshow("webcam detection (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ssdlite")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--score-thresh", type=float, default=0.4)
    ap.add_argument("--camera", type=int, default=0)
    a = ap.parse_args()
    main(a.model, a.device, a.score_thresh, a.camera)
