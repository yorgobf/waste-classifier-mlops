"""Backend configuration, read from environment variables only (twelve-factor).

The MLflow connection itself (MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME/PASSWORD) is read by
MLflow directly from the environment, so it is not repeated here.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Written by the Dockerfile next to backend/ (/app/BUILD_SHA); absent in local development.
BUILD_SHA_FILE = Path(__file__).resolve().parent.parent / "BUILD_SHA"

DEFAULT_MODEL_NAME = "waste-classifier"
DEFAULT_MODEL_ALIAS = "champion"
DEFAULT_MAX_UPLOAD_MB = 5.0
DEFAULT_LOG_LEVEL = "INFO"


@dataclass(frozen=True)
class Settings:
    model_name: str = DEFAULT_MODEL_NAME
    model_alias: str = DEFAULT_MODEL_ALIAS
    # Overrides the registry lookup: any MLflow model URI or local model folder (tests, CI).
    model_uri: str | None = None
    max_upload_mb: float = DEFAULT_MAX_UPLOAD_MB
    log_level: str = DEFAULT_LOG_LEVEL
    # The commit the image was built from (baked in by the Dockerfile). Deploy checks use it to
    # tell the NEW instance from the old one, which keeps answering until the switch-over.
    git_sha: str = "unknown"

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)

    @classmethod
    def from_env(cls) -> Settings:
        def get(name: str, default: str) -> str:
            return os.environ.get(name, "").strip() or default

        max_mb = float(get("MAX_UPLOAD_MB", str(DEFAULT_MAX_UPLOAD_MB)))
        if max_mb <= 0:
            raise ValueError(f"MAX_UPLOAD_MB must be positive, got {max_mb}")
        return cls(
            model_name=get("MODEL_NAME", DEFAULT_MODEL_NAME),
            model_alias=get("MODEL_ALIAS", DEFAULT_MODEL_ALIAS),
            model_uri=os.environ.get("MODEL_URI", "").strip() or None,
            max_upload_mb=max_mb,
            log_level=get("LOG_LEVEL", DEFAULT_LOG_LEVEL).upper(),
            git_sha=get("GIT_SHA", "") or build_sha_from_file() or "unknown",
        )


def build_sha_from_file(path: Path | None = None) -> str | None:
    """The commit recorded in the image at build time, if the file exists and isn't empty."""
    path = path or BUILD_SHA_FILE
    try:
        sha = path.read_text().strip()
    except OSError:
        return None
    return sha if sha and sha != "unknown" else None
