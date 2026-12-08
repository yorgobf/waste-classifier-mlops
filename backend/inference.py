"""Turn one RGB image into a prediction, using the SAME eval transforms as training/evaluation."""

from __future__ import annotations

import torch
from PIL import Image
from torch import nn

from waste.labels import CLASSES, bin_for
from waste.preprocessing import eval_transforms

_TRANSFORM = eval_transforms()  # stateless, so one instance can be shared across requests


@torch.no_grad()
def predict_image(model: nn.Module, image: Image.Image) -> dict:
    """Class probabilities for one image: {label, confidence, top3, bin, probabilities}."""
    x = _TRANSFORM(image).unsqueeze(0)
    probs = torch.softmax(model(x), dim=1)[0]
    ranked = torch.argsort(probs, descending=True).tolist()
    top3 = [{"label": CLASSES[i], "confidence": float(probs[i])} for i in ranked[:3]]
    label = top3[0]["label"]
    return {
        "label": label,
        "confidence": top3[0]["confidence"],
        "top3": top3,
        "bin": bin_for(label),
        "probabilities": {c: float(p) for c, p in zip(CLASSES, probs, strict=True)},
    }
