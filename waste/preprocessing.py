"""Image preprocessing shared by training and serving.

This is the ONLY place where images are resized and normalized. Both ``ml/train.py``
/ ``ml/evaluate.py`` and ``backend/`` import from here, which prevents
training/serving skew (the live model seeing differently prepared images than it was
trained on).

TODO (Phase 2):
- IMAGE_SIZE / resize constants and ImageNet mean/std.
- ``eval_transforms()``: Resize -> CenterCrop -> ToTensor -> Normalize.
- ``train_transforms()``: RandomResizedCrop, flip, ColorJitter, then the same Normalize.
- ``load_image(bytes) -> PIL.Image`` that always calls ``.convert("RGB")``.
"""
