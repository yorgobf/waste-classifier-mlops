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


def bn_means(block):
    return [m.running_mean.clone() for m in block.modules() if hasattr(m, "running_mean")]


def same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def test_frozen_backbone_batchnorm_stats_do_not_change():
    from ml.model import set_train_mode

    model = set_train_mode(build_model(weights=None, unfreeze_blocks=2))
    blocks = list(model.features.children())
    assert all(not b.training for b in blocks[:-2])
    assert all(b.training for b in blocks[-2:]) and model.classifier.training

    frozen_before, open_before = bn_means(blocks[0]), bn_means(blocks[-1])
    model(torch.randn(4, 3, 224, 224) * 5)
    assert same(frozen_before, bn_means(blocks[0]))  # frozen block: stats untouched
    assert not same(open_before, bn_means(blocks[-1]))  # trainable block: stats adapt
