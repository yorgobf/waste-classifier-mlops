"""Shared pytest fixtures.

TODO (Phase 3): a temporary file-based MLflow registry with a tiny random-weight model,
so tests and CI never touch DagsHub; sample image fixtures from tests/fixtures/.
"""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from waste.labels import CLASSES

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
