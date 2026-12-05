"""Tests for ml.data: labels from the manifest, stratified val split, eval kept separate."""

from collections import Counter

import pytest
import torch

from ml import make_splits as ms
from ml.data import build_loaders, read_manifest, stratified_split
from waste.labels import CLASS_TO_IDX, NUM_CLASSES


@pytest.fixture(scope="module")
def dataset(raw_dir, tmp_path_factory):
    out = tmp_path_factory.mktemp("ds") / "realwaste"
    listing, _ = ms.list_raw_images(raw_dir)
    ms.write_dataset(ms.build_plan(listing, "v2"), out, "v2", size=64)
    return out


def test_labels_come_from_manifest(dataset):
    for s in read_manifest(dataset, "train"):
        assert s.label == CLASS_TO_IDX[s.path.parent.name]


def test_val_is_stratified_and_disjoint(dataset):
    samples = read_manifest(dataset, "train")
    train, val = stratified_split(samples, 0.10, seed=42)
    assert not {s.path for s in train} & {s.path for s in val}
    assert len(train) + len(val) == len(samples)
    per_class = Counter(s.label for s in samples)
    val_per_class = Counter(s.label for s in val)
    for label, n in per_class.items():
        assert val_per_class[label] == pytest.approx(0.10 * n, abs=1)
    assert stratified_split(samples, 0.10, 42) == (train, val)  # deterministic


def test_val_comes_only_from_train_split(dataset):
    eval_paths = {s.path for s in read_manifest(dataset, "eval")}
    loaders = build_loaders(dataset, batch_size=8, num_workers=0)
    for name in ("train", "val"):
        assert not {s.path for s in loaders[name].dataset.samples} & eval_paths
    assert {s.path for s in loaders["eval"].dataset.samples} == eval_paths


def test_loader_batches(dataset):
    x, y = next(iter(build_loaders(dataset, batch_size=4, num_workers=0)["eval"]))
    assert x.shape == (4, 3, 224, 224)
    assert y.dtype == torch.int64 and int(y.max()) < NUM_CLASSES


def test_unknown_label_in_manifest_is_rejected(tmp_path):
    (tmp_path / "manifest.csv").write_text(
        "path,label,sha256,split\ntrain/X/a.jpg,Batteries,0,train\n"
    )
    with pytest.raises(ValueError, match="Batteries"):
        read_manifest(tmp_path, "train")
