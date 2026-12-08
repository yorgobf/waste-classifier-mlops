"""Save a tiny random-weight model as an MLflow model folder, for running the container without a
registry (CI smoke tests, local Docker checks):

    python -m tests.fixtures.make_test_model build/test-model
    docker run -e MODEL_URI=/model -v "$PWD/build/test-model:/model:ro" -p 8000:8000 \
        waste-classifier

It predicts nonsense, but has the same input/output shape as the real model:
(N, 3, 224, 224) -> (N, 9).
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import mlflow.pytorch

from tests.conftest import tiny_model


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__)
        return 2
    out = Path(argv[0])
    if out.exists():
        shutil.rmtree(out)  # save_model refuses to overwrite
    mlflow.pytorch.save_model(tiny_model(), out, pip_requirements=["torch"])
    print(f"saved test model to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
