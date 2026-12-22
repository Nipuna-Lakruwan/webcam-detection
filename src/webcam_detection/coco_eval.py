"""Run a torchvision detector over a COCO image set and score it with the official COCOeval (pycocotools).

torchvision detection models return boxes in the original image's pixel coordinates and use COCO category ids
directly as class labels, so detections map to COCO-format results without a lookup table.
"""
import contextlib
import io
import json
from pathlib import Path

import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


@torch.no_grad()
def detections_for(model, transform, coco: COCO, img_dir: Path, device: str, score_thresh: float = 0.05):
    results = []
    for img_id in coco.getImgIds():
        info = coco.loadImgs(img_id)[0]
        im = Image.open(img_dir / info["file_name"]).convert("RGB")
        out = model([transform(im).to(device)])[0]
        boxes, labels, scores = out["boxes"].cpu(), out["labels"].cpu(), out["scores"].cpu()
        keep = scores >= score_thresh
        for b, l, s in zip(boxes[keep], labels[keep], scores[keep]):
            x1, y1, x2, y2 = b.tolist()
            results.append({"image_id": img_id, "category_id": int(l),
                            "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(s)})
    return results


def evaluate(ann_file: Path, results: list) -> dict:
    if not results:
        return {"mAP": 0.0, "mAP50": 0.0, "mAP75": 0.0, "mAP_small": 0.0, "mAP_medium": 0.0, "mAP_large": 0.0}
    coco = COCO(str(ann_file))
    with contextlib.redirect_stdout(io.StringIO()):
        dt = coco.loadRes(results)
        ev = COCOeval(coco, dt, "bbox")
        ev.evaluate(); ev.accumulate(); ev.summarize()
    s = ev.stats
    return {"mAP": float(s[0]), "mAP50": float(s[1]), "mAP75": float(s[2]),
            "mAP_small": float(s[3]), "mAP_medium": float(s[4]), "mAP_large": float(s[5])}
