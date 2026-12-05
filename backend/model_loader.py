"""Resolve and load the production model from the MLflow registry.

TODO (Phase 3):
- Resolve MODEL_NAME@MODEL_ALIAS (e.g. waste-classifier@champion) to a concrete version.
- Load it with mlflow.pytorch.load_model and switch to eval mode.
- MODEL_URI env var overrides the registry lookup (local test model for tests/CI).
- Keep loaded state (model, version, run id, ready flag) for the API.
"""
