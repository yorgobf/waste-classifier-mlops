"""Tests for ml.model: head size, freezing, and that the model is a plain torchvision class."""

import torch
from torchvision.models import MobileNetV3

from ml.model import build_model, count_trainable
from waste.labels import NUM_CLASSES


def test_output_shape():
    model = build_model(weights=None).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, NUM_CLASSES)


def test_only_head_trainable_when_frozen():
    model = build_model(weights=None, unfreeze_blocks=0)
    assert all(not p.requires_grad for p in model.features.parameters())
    assert all(p.requires_grad for p in model.classifier.parameters())
    assert count_trainable(model) == sum(p.numel() for p in model.classifier.parameters())


def test_unfreezing_adds_trainable_params():
    frozen = count_trainable(build_model(weights=None, unfreeze_blocks=0))
    two = build_model(weights=None, unfreeze_blocks=2)
    assert count_trainable(two) > frozen
    blocks = list(two.features.children())
    assert all(p.requires_grad for b in blocks[-2:] for p in b.parameters())
    assert all(not p.requires_grad for b in blocks[:-2] for p in b.parameters())


def test_plain_torchvision_class():
    # A custom subclass would need our code installed to unpickle the model in the backend.
    assert type(build_model(weights=None)) is MobileNetV3
