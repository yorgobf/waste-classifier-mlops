"""Tests for ml.evaluate: metric values on known cases, evaluate() on a model, the plot."""

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml.evaluate import compute_metrics, evaluate, metric_key, save_confusion_matrix, scalar_metrics
from waste.labels import CLASSES, NUM_CLASSES


def test_perfect_predictions():
    y = np.arange(NUM_CLASSES).repeat(3)
    m = compute_metrics(y, y)
    assert m["macro_f1"] == 1.0
    assert m["accuracy"] == 1.0
    assert all(m[metric_key(c)] == 1.0 for c in CLASSES)
    assert np.array_equal(np.diag(m["confusion_matrix"]), np.full(NUM_CLASSES, 3))


def test_known_confusion_case():
    # Classes 0 and 1 only: 2 of class 0 (one predicted as 1), 2 of class 1 (both right).
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]
    m = compute_metrics(y_true, y_pred)
    # class 0: precision 1, recall 0.5 -> F1 2/3; class 1: precision 2/3, recall 1 -> F1 0.8
    assert m[metric_key(CLASSES[0])] == pytest.approx(2 / 3)
    assert m[metric_key(CLASSES[1])] == pytest.approx(0.8)
    # macro averages over ALL 9 classes; the 7 absent ones score 0
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0.8) / NUM_CLASSES)
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["confusion_matrix"][0, 1] == 1


def test_metric_key_has_no_spaces():
    assert metric_key("Miscellaneous Trash") == "f1_Miscellaneous_Trash"


class AlwaysClass(nn.Module):
    """Predicts one fixed class (test helper only)."""

    def __init__(self, cls):
        super().__init__()
        self.cls = cls

    def forward(self, x):
        logits = torch.zeros(len(x), NUM_CLASSES)
        logits[:, self.cls] = 10.0
        return logits


def test_evaluate_runs_model_over_loader():
    y = torch.tensor([2, 2, 2, 5])
    loader = DataLoader(TensorDataset(torch.zeros(4, 3, 8, 8), y), batch_size=3)
    m = evaluate(AlwaysClass(2), loader)
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["loss"] > 0
    scalars = scalar_metrics(m)
    assert "confusion_matrix" not in scalars and "macro_f1" in scalars


def test_save_confusion_matrix(tmp_path):
    cm = np.eye(NUM_CLASSES, dtype=int) * 5
    path = save_confusion_matrix(cm, tmp_path / "cm.png")
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
