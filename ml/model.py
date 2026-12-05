"""MobileNetV3-Large transfer-learning model.

build_model() returns a plain torchvision MobileNetV3 (no custom nn.Module subclass), so a model
pickled by mlflow.pytorch can be loaded by the backend with only torch + torchvision installed.
The model outputs logits; apply softmax at inference time.
"""

from __future__ import annotations

from torch import nn
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

from waste.labels import NUM_CLASSES

BACKBONE = "mobilenet_v3_large"


def build_model(weights: str | None = "DEFAULT", unfreeze_blocks: int = 0) -> nn.Module:
    """Pretrained MobileNetV3-Large with a new 9-class head.

    weights: "DEFAULT" (ImageNet weights, downloaded once) or None (random init, for tests).
    unfreeze_blocks: 0 trains only the classifier head; N > 0 also trains the last N feature blocks.
    """
    w = MobileNet_V3_Large_Weights.DEFAULT if weights == "DEFAULT" else None
    model = mobilenet_v3_large(weights=w)
    for p in model.features.parameters():
        p.requires_grad = False
    if unfreeze_blocks > 0:
        for block in list(model.features.children())[-unfreeze_blocks:]:
            for p in block.parameters():
                p.requires_grad = True
    # The original classifier is Linear(960,1280) -> Hardswish -> Dropout -> Linear(1280,1000).
    # Replace only the last layer; the earlier head layers stay trainable (they're new to the task).
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, NUM_CLASSES)
    return model


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
