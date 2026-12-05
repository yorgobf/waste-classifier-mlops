"""Validate a dataset version against the data contract; exit non-zero on failure.

TODO (Phase 1):
- every image decodes
- every label is one of waste.labels.CLASSES
- each class has at least a minimum number of images
- no sha256 appears in both the training and the evaluation split
"""
