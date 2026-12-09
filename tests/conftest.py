"""Shared pytest fixtures.

Nothing here touches DagsHub or Azure: MLflow points at a temporary local folder, and the models are
tiny random-weight networks that are fast to log and load.
"""

import io
import os
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from waste.labels import CLASSES, NUM_CLASSES

# Uneven class sizes, like the real dataset, so stratification is actually tested.
SYNTHETIC_CLASS_SIZES = dict(zip(CLASSES, [40, 60, 30, 50, 45, 55, 70, 35, 65], strict=True))


def make_raw_dataset(root: Path, sizes: dict[str, int] = SYNTHETIC_CLASS_SIZES) -> Path:
    """Write a tiny RealWaste-like raw folder (one folder per class, random-noise JPEGs)."""
    rng = np.random.default_rng(0)
    for cls, n in sizes.items():
        folder = root / cls
        folder.mkdir(parents=True)
        for i in range(n):
            pixels = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(folder / f"{cls.replace(' ', '_')}_{i + 1}.jpg")
    return root


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory) -> Path:
    """A synthetic raw dataset shared by all tests (read-only)."""
    return make_raw_dataset(tmp_path_factory.mktemp("raw"))


@pytest.fixture
def tiny_dataset(tmp_path) -> Path:
    """A tiny processed dataset version ("v2": train + eval splits, manifest, VERSION file) plus
    the DVC pointer file next to it, like data/realwaste after `dvc pull`."""
    from ml import make_splits as ms

    raw = make_raw_dataset(tmp_path / "raw", {c: 7 for c in CLASSES})
    out = tmp_path / "data" / "realwaste"
    listing, _ = ms.list_raw_images(raw)
    ms.write_dataset(ms.build_plan(listing, "v2"), out, "v2", size=64)
    (tmp_path / "data" / "realwaste.dvc").write_text(
        "outs:\n- md5: 0123456789abcdef0123456789abcdef.dir\n  nfiles: 65\n  path: realwaste\n"
    )
    return out


@pytest.fixture
def mlflow_local(tmp_path, monkeypatch):
    """Point MLflow (tracking + registry) at a throwaway local folder, never at DagsHub.

    Environment variables set here win over .env, because python-dotenv does not override
    variables that already exist.
    """
    import mlflow

    uri = (tmp_path / "mlruns").as_uri()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "pytest")
    for var in ("MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"):
        monkeypatch.setenv(var, "")
    mlflow.set_tracking_uri(uri)
    yield uri
    mlflow.end_run()  # a test that failed mid-run must not leave it active for the next one
    mlflow.set_tracking_uri("")  # back to "read from the environment"
    # mlflow.set_experiment() (called by ml.train) remembers the experiment ID for the whole
    # process: in a module global AND in the MLFLOW_EXPERIMENT_ID environment variable. Each test
    # has its own store, where that ID doesn't exist, so forget both. (MLflow 2.x has no public
    # way to unset the global.)
    import mlflow.tracking.fluent as fluent

    fluent._active_experiment_id = None
    os.environ.pop("MLFLOW_EXPERIMENT_ID", None)


# --- Backend fixtures ---------------------------------------------------------------------------

TEST_MODEL_NAME = "waste-classifier-test"


def tiny_model(seed: int = 0) -> nn.Module:
    """A random-weight stand-in for the real model: (N, 3, 224, 224) -> (N, 9) logits.

    Built only from standard torch layers, so MLflow can pickle and reload it anywhere.
    """
    torch.manual_seed(seed)
    return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, NUM_CLASSES)).eval()


def log_tiny_model(seed: int, register_as: str | None = TEST_MODEL_NAME) -> str:
    """Log a tiny model in its own run (and optionally register it); returns the run id."""
    import mlflow
    import mlflow.pytorch

    with mlflow.start_run() as run:
        mlflow.pytorch.log_model(
            tiny_model(seed),
            "model",
            registered_model_name=register_as,
            pip_requirements=["torch"],  # skip MLflow's slow requirement inference
        )
    return run.info.run_id


@pytest.fixture
def registry(mlflow_local):
    """A local registry where version 1 is the champion and version 2 is a newer candidate.

    The app must serve version 1: the alias decides, not "the latest version".
    """
    from mlflow import MlflowClient

    run_ids = {"1": log_tiny_model(seed=1), "2": log_tiny_model(seed=2)}
    MlflowClient().set_registered_model_alias(TEST_MODEL_NAME, "champion", "1")
    return run_ids


@pytest.fixture
def local_model_dir(tmp_path) -> Path:
    """A tiny model saved to a plain folder, as used with MODEL_URI in CI (no registry)."""
    import mlflow.pytorch

    path = tmp_path / "test-model"
    mlflow.pytorch.save_model(tiny_model(), path, pip_requirements=["torch"])
    return path


def wait_ready(client, timeout: float = 30.0) -> None:
    """Poll /ready until the background model loading has finished."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if client.get("/ready").status_code == 200:
            return
        time.sleep(0.05)
    raise AssertionError(f"app not ready after {timeout}s: {client.get('/ready').json()}")


@pytest.fixture
def client(registry):
    """A test client for an app serving TEST_MODEL_NAME@champion, already loaded."""
    from fastapi.testclient import TestClient

    from backend.main import create_app
    from backend.settings import Settings

    app = create_app(Settings(model_name=TEST_MODEL_NAME, max_upload_mb=1))
    with TestClient(app) as c:
        wait_ready(c)
        yield c


def image_bytes(mode: str = "RGB", size=(64, 48), fmt: str = "JPEG", seed: int = 0) -> bytes:
    """Encode a random image in memory (mode RGB, L, RGBA, P ...; format JPEG, PNG, WEBP ...)."""
    rng = np.random.default_rng(seed)
    channels = {"RGB": 3, "RGBA": 4}.get(mode, 1)
    shape = (size[1], size[0], channels) if channels > 1 else (size[1], size[0])
    img = Image.fromarray(rng.integers(0, 256, size=shape, dtype=np.uint8).squeeze())
    if img.mode != mode:
        img = img.convert(mode)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()
