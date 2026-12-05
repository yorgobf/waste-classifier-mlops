"""Datasets and loaders built from a dataset version's manifest.csv.

Labels come from manifest.csv mapped through waste.labels.CLASS_TO_IDX, never from folder
order, so the class index is the same in training, evaluation and serving.

Splits:
- train: the manifest's train split minus a stratified validation slice
- val:   ``val_fraction`` of the train split (per class), for early stopping / model selection
- eval:  the held-out eval split; only used to score the final model, NEVER for training,
         validation or early stopping
"""

from __future__ import annotations

import csv
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from waste.labels import CLASS_TO_IDX
from waste.preprocessing import eval_transforms, load_image, train_transforms

DEFAULT_VAL_FRACTION = 0.10


@dataclass(frozen=True)
class Sample:
    path: Path
    label: int


def read_manifest(data_dir: Path, split: str) -> list[Sample]:
    """Samples of one split ("train" or "eval") from data_dir/manifest.csv."""
    data_dir = Path(data_dir)
    with open(data_dir / "manifest.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    unknown = sorted({r["label"] for r in rows} - set(CLASS_TO_IDX))
    if unknown:
        raise ValueError(f"unknown labels in manifest: {unknown} (run ml.validate_data first)")
    return [Sample(data_dir / r["path"], CLASS_TO_IDX[r["label"]]) for r in rows]


def stratified_split(
    samples: list[Sample], val_fraction: float = DEFAULT_VAL_FRACTION, seed: int = 42
) -> tuple[list[Sample], list[Sample]]:
    """Split samples into (train, val), taking val_fraction of each class (seeded)."""
    by_class: dict[int, list[Sample]] = defaultdict(list)
    for s in samples:
        by_class[s.label].append(s)
    train, val = [], []
    for label in sorted(by_class):
        items = sorted(by_class[label], key=lambda s: s.path.as_posix())
        random.Random(f"{seed}:val:{label}").shuffle(items)
        n_val = round(len(items) * val_fraction)
        if val_fraction > 0 and len(items) > 1:  # every class gets at least 1 val and 1 train image
            n_val = min(max(n_val, 1), len(items) - 1)
        val += items[:n_val]
        train += items[n_val:]
    return train, val


class ManifestDataset(Dataset):
    """Images + integer labels; the image is loaded with the shared preprocessing module."""

    def __init__(self, samples: list[Sample], transform):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        s = self.samples[i]
        return self.transform(load_image(s.path)), s.label


def build_loaders(
    data_dir: Path,
    batch_size: int = 32,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    seed: int = 42,
    num_workers: int = 2,
) -> dict[str, DataLoader]:
    """DataLoaders for "train", "val" and "eval"."""
    train_samples, val_samples = stratified_split(
        read_manifest(data_dir, "train"), val_fraction, seed
    )
    eval_samples = read_manifest(data_dir, "eval")
    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "persistent_workers": num_workers > 0,
    }
    generator = torch.Generator().manual_seed(seed)
    return {
        "train": DataLoader(
            ManifestDataset(train_samples, train_transforms()),
            shuffle=True,
            generator=generator,
            **common,
        ),
        "val": DataLoader(ManifestDataset(val_samples, eval_transforms()), shuffle=False, **common),
        "eval": DataLoader(
            ManifestDataset(eval_samples, eval_transforms()), shuffle=False, **common
        ),
    }
