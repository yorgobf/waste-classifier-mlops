"""Train a MobileNetV3 transfer-learning model and log the run to MLflow.

TODO (Phase 2):
- Transforms from waste.preprocessing (training augmentation + shared eval transforms).
- Pretrained backbone, frozen; new 9-class head (waste.labels.NUM_CLASSES).
- ~10% of the TRAINING images for validation / early stopping (never the held-out set).
- MLflow tags: git_sha, dataset_version, dvc_md5. Params: lr, epochs, backbone, image size, seed.
  Metrics: macro-F1, accuracy, per-class F1. Artifacts: confusion matrix, report, labels.json.
- mlflow.pytorch.log_model(model, "model", signature=...).
"""
