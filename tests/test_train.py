"""Smoke test for ml.train: one tiny run logged to a local MLflow store, then reloaded."""

import mlflow
import mlflow.pytorch
import pytest
import torch
from mlflow import MlflowClient

from ml import make_splits as ms
from ml import train
from tests.conftest import make_raw_dataset
from waste.labels import CLASSES, NUM_CLASSES

REQUIRED_TAGS = {"git_sha", "git_dirty", "dataset_version", "dvc_md5", "data_nfiles"}
REQUIRED_PARAMS = {
    "lr",
    "epochs",
    "batch_size",
    "unfreeze_blocks",
    "patience",
    "seed",
    "backbone",
    "resize",
    "crop",
    "val_fraction",
}
REQUIRED_METRICS = {
    "train_loss",
    "val_loss",
    "val_macro_f1",
    "epoch_seconds",
    "eval_macro_f1",
    "eval_accuracy",
    "train_seconds",
}


@pytest.fixture
def tiny_dataset(tmp_path):
    raw = make_raw_dataset(tmp_path / "raw", {c: 7 for c in CLASSES})
    out = tmp_path / "data" / "realwaste"
    listing, _ = ms.list_raw_images(raw)
    ms.write_dataset(ms.build_plan(listing, "v2"), out, "v2", size=64)
    (tmp_path / "data" / "realwaste.dvc").write_text(
        "outs:\n- md5: 0123456789abcdef0123456789abcdef.dir\n  nfiles: 65\n  path: realwaste\n"
    )
    return out


def test_training_run_is_logged_and_loadable(tiny_dataset, mlflow_local):
    summary = train.main(
        [
            "--data-dir",
            str(tiny_dataset),
            "--epochs",
            "1",
            "--batch-size",
            "16",
            "--weights",
            "none",
            "--num-workers",
            "0",
            "--run-name",
            "smoke",
            "--register-as",
            "pytest-model",
        ]
    )
    run = MlflowClient().get_run(summary["run_id"])

    assert REQUIRED_TAGS <= set(run.data.tags)
    assert run.data.tags["dataset_version"] == "v2"
    assert run.data.tags["dvc_md5"] == "0123456789abcdef0123456789abcdef.dir"
    assert run.data.tags["data_nfiles"] == "65"
    assert len(run.data.tags["git_sha"]) in (40, len("unknown"))
    assert REQUIRED_PARAMS <= set(run.data.params)
    assert REQUIRED_METRICS <= set(run.data.metrics)
    assert {f"eval_f1_{c.replace(' ', '_')}" for c in CLASSES} <= set(run.data.metrics)
    assert 0.0 <= run.data.metrics["eval_macro_f1"] <= 1.0

    artifacts = {a.path for a in MlflowClient().list_artifacts(run.info.run_id)}
    assert {
        "confusion_matrix.png",
        "classification_report.txt",
        "labels.json",
        "model",
    } <= artifacts

    assert summary["registered_version"] == "1"
    for uri in (f"runs:/{run.info.run_id}/model", "models:/pytest-model/1"):
        model = mlflow.pytorch.load_model(uri, map_location="cpu")
        with torch.no_grad():
            assert model(torch.randn(3, 3, 224, 224)).shape == (3, NUM_CLASSES)


def test_data_info_without_dvc_file(tmp_path):
    (tmp_path / "VERSION").write_text("v1\n")
    info = train.data_info(tmp_path)
    assert info["dataset_version"] == "v1"
    assert info["dvc_md5"] == "unknown"


def test_pip_requirements_are_minimal():
    reqs = train.pip_requirements()
    assert [r.split("==")[0] for r in reqs] == ["torch", "torchvision"]
    assert all("+" not in r for r in reqs)


def test_tracking_location_hides_credentials(monkeypatch):
    import mlflow

    mlflow.set_tracking_uri("https://user:secret@dagshub.com/owner/repo.mlflow")
    try:
        assert train.tracking_location() == "https://dagshub.com/owner/repo.mlflow"
    finally:
        mlflow.set_tracking_uri("")


def test_tracking_location_flags_local_store(mlflow_local):
    assert train.tracking_location().startswith("LOCAL")
