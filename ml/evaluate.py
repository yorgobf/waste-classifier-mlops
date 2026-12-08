"""Score a model on a dataset split (by default the held-out eval split).

    python -m ml.evaluate --model-uri models:/waste-classifier-dev/1 --data-dir data/realwaste
    python -m ml.evaluate --model-uri models:/waste-classifier-dev@champion --output-json m.json

Metrics: macro_f1 (the primary metric), accuracy, f1_<Class_Name> per class, mean loss,
plus the confusion matrix and a text classification report.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader

from waste.labels import CLASSES, NUM_CLASSES


def metric_key(class_name: str) -> str:
    """'Food Organics' -> 'f1_Food_Organics' (MLflow metric names can't contain spaces)."""
    return "f1_" + class_name.replace(" ", "_")


def compute_metrics(y_true, y_pred) -> dict:
    """Metrics from integer labels and predictions (class indices from waste.labels)."""
    labels = list(range(NUM_CLASSES))
    per_class = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    metrics = {
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        **{metric_key(c): float(f) for c, f in zip(CLASSES, per_class, strict=True)},
    }
    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=labels)
    metrics["classification_report"] = classification_report(
        y_true, y_pred, labels=labels, target_names=list(CLASSES), digits=3, zero_division=0
    )
    return metrics


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader) -> dict:
    """Run the model over a loader: compute_metrics(...) plus the mean cross-entropy "loss"."""
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total_loss, y_true, y_pred = 0.0, [], []
    for x, y in loader:
        logits = model(x)
        total_loss += loss_fn(logits, y).item()
        y_true.append(y.numpy())
        y_pred.append(logits.argmax(dim=1).numpy())
    y_true, y_pred = np.concatenate(y_true), np.concatenate(y_pred)
    metrics = compute_metrics(y_true, y_pred)
    metrics["loss"] = total_loss / len(y_true)
    return metrics


def scalar_metrics(metrics: dict) -> dict[str, float]:
    """Only the numeric metrics (drops the confusion matrix and the report)."""
    return {k: v for k, v in metrics.items() if isinstance(v, float)}


def save_confusion_matrix(cm, path: Path) -> Path:
    """Save a labelled confusion-matrix heatmap as PNG (headless Agg backend)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(NUM_CLASSES), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(NUM_CLASSES), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (eval split)")
    threshold = cm.max() / 2 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                int(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
                fontsize=8,
            )
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return Path(path)


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    load_dotenv()
    parser = argparse.ArgumentParser(description="Score an MLflow model on a dataset split.")
    parser.add_argument("--model-uri", required=True, help="e.g. models:/<name>/<version>")
    parser.add_argument("--data-dir", type=Path, default=Path("data/realwaste"))
    parser.add_argument("--split", default="eval", choices=["eval", "train"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--output-json", type=Path, help="also write the scalar metrics here")
    args = parser.parse_args(argv)

    import mlflow.pytorch

    from ml.data import ManifestDataset, read_manifest
    from waste.preprocessing import eval_transforms

    model = mlflow.pytorch.load_model(args.model_uri, map_location="cpu")
    loader = DataLoader(
        ManifestDataset(read_manifest(args.data_dir, args.split), eval_transforms()),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    metrics = evaluate(model, loader)
    print(f"model {args.model_uri} on {args.data_dir} ({args.split} split)")
    print(metrics["classification_report"])
    scalars = scalar_metrics(metrics)
    print(json.dumps({k: round(v, 4) for k, v in scalars.items()}, indent=2))
    if args.output_json:
        args.output_json.write_text(json.dumps(scalars, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
