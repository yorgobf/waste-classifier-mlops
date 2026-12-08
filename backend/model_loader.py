"""Resolve and load the production model from the MLflow registry.

The app never loads a fixed file. At startup it asks the registry which version the alias
(MODEL_NAME@MODEL_ALIAS, e.g. waste-classifier@champion) points to, then loads THAT concrete
version. Resolving first and loading models:/<name>/<version> (not models:/<name>@<alias>) means
the version we report is guaranteed to be the one we serve, even if someone moves the alias while
we are loading.

MODEL_URI overrides the lookup (a local model folder or any MLflow URI), for tests and CI.

    python -m backend.model_loader      # print what the app WOULD serve, as JSON (no download)

Deploy workflows run this inside the image to learn the champion version they must see live.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass

import torch
from torch import nn

from backend.settings import Settings
from waste.labels import NUM_CLASSES
from waste.preprocessing import CROP

LOCAL_VERSION = "local"  # reported as the version when MODEL_URI bypasses the registry


@dataclass(frozen=True)
class ModelInfo:
    name: str | None
    alias: str | None
    version: str
    run_id: str | None
    uri: str


def resolve_model(settings: Settings, client=None) -> ModelInfo:
    """Which model to load: MODEL_URI if set, otherwise the version the registry alias points to.

    Raises MlflowException if the model or the alias does not exist.
    """
    if settings.model_uri:
        return ModelInfo(None, None, LOCAL_VERSION, None, settings.model_uri)
    from mlflow import MlflowClient

    client = client or MlflowClient()
    mv = client.get_model_version_by_alias(settings.model_name, settings.model_alias)
    version = str(mv.version)
    return ModelInfo(
        name=settings.model_name,
        alias=settings.model_alias,
        version=version,
        run_id=mv.run_id,
        uri=f"models:/{settings.model_name}/{version}",
    )


def check_model(model: nn.Module) -> None:
    """Run one dummy image through the model: fails fast on a wrong model and warms it up."""
    with torch.no_grad():
        out = model(torch.zeros(1, 3, CROP, CROP))
    if tuple(out.shape) != (1, NUM_CLASSES):
        raise ValueError(f"model outputs shape {tuple(out.shape)}, expected (1, {NUM_CLASSES})")


def load_model(settings: Settings) -> tuple[nn.Module, ModelInfo]:
    """Resolve, download and load the model on CPU in eval mode, and check its output size."""
    import mlflow.pytorch

    info = resolve_model(settings)
    model = mlflow.pytorch.load_model(info.uri, map_location="cpu")
    model.eval()
    check_model(model)
    return model, info


def main() -> int:
    print(json.dumps(asdict(resolve_model(Settings.from_env()))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
