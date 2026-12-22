"""torchvision COCO detectors, loaded by name. All weights are BSD-licensed (torchvision), so the repo carries no
AGPL obligation (unlike Ultralytics YOLO).

Each entry pairs a constructor with its pretrained-weights enum. The weights object also carries the preprocessing
transform and the COCO category names, so inference needs nothing hard-coded.
"""
from dataclasses import dataclass
from typing import Callable

import torch
from torchvision.models import detection as D

DEVICES = ["cpu", "mps"]


@dataclass
class ModelSpec:
    key: str
    label: str
    ctor: Callable
    weights: object


REGISTRY = {
    "ssdlite": ModelSpec(
        "ssdlite", "SSDlite320 MobileNetV3",
        D.ssdlite320_mobilenet_v3_large,
        D.SSDLite320_MobileNet_V3_Large_Weights.COCO_V1,
    ),
    "fasterrcnn": ModelSpec(
        "fasterrcnn", "Faster R-CNN ResNet50-FPN",
        D.fasterrcnn_resnet50_fpn,
        D.FasterRCNN_ResNet50_FPN_Weights.COCO_V1,
    ),
    "retinanet": ModelSpec(
        "retinanet", "RetinaNet ResNet50-FPN",
        D.retinanet_resnet50_fpn,
        D.RetinaNet_ResNet50_FPN_Weights.COCO_V1,
    ),
}


def available(device: str) -> bool:
    if device == "mps":
        return torch.backends.mps.is_available()
    if device == "cuda":
        return torch.cuda.is_available()
    return True


def load(key: str, device: str = "cpu"):
    spec = REGISTRY[key]
    model = spec.ctor(weights=spec.weights, box_score_thresh=0.0)
    model.eval().to(device)
    return model, spec.weights.transforms(), spec.weights.meta["categories"]
