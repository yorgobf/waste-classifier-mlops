"""Build the dataset versions from the raw RealWaste download.

TODO (Phase 1):
- Fixed seed, stratified sampling (each split keeps the class proportions).
- Split off the held-out evaluation set (15%) FIRST; it never changes between versions.
- v1 = 60% of the remaining images; v2 = all of them.
- v2-bad = v2 with ~30% of training labels shuffled (for the "champion kept" demo).
- broken = v2 + a corrupt file + an unknown label folder (for the validation-failure demo).
- Write manifest.csv with columns: path, label, sha256, split.
- Input/output paths come from CLI arguments or environment variables, never hardcoded.
"""
