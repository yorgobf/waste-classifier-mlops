"""Validate a dataset version against the data contract.

Usage:
    python -m ml.validate_data data/realwaste [--min-images 20]

Checks:
- every file decodes as an RGB-convertible image of at least MIN_SIDE x MIN_SIDE
- every class folder name is one of waste.labels.CLASSES (unknown folders are errors)
- every class has at least MIN_IMAGES_PER_CLASS images in train and in eval
  (default 20; override with --min-images or the MIN_IMAGES_PER_CLASS env var)
- manifest.csv matches the files on disk (paths, labels, splits and sha256)
- no sha256 appears in both train and eval

Exits with code 1 and prints every problem if any check fails, so a CI/CT workflow stops.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image

from ml.make_splits import sha256_file
from waste.labels import CLASSES

SPLITS = ("train", "eval")
MIN_SIDE = 64
DEFAULT_MIN_IMAGES = 20
MANIFEST_COLUMNS = ["path", "label", "sha256", "split"]


def check_image(path: Path, min_side: int = MIN_SIDE) -> str | None:
    """Return a problem description, or None if the image is usable."""
    try:
        with Image.open(path) as img:
            img = img.convert("RGB")  # forces a full decode
            w, h = img.size
    except Exception as exc:  # PIL raises many different exception types
        return f"cannot decode image: {path} ({type(exc).__name__})"
    if w < min_side or h < min_side:
        return f"image too small: {path} is {w}x{h} (minimum {min_side}x{min_side})"
    return None


def validate_dataset(root: Path, min_images: int = DEFAULT_MIN_IMAGES) -> list[str]:
    """Check the data contract for one dataset version. Returns a list of problems (empty = OK)."""
    root = Path(root)
    problems: list[str] = []
    for split in SPLITS:
        if not (root / split).is_dir():
            problems.append(f"missing split folder: {root / split}")
    manifest_path = root / "manifest.csv"
    if not manifest_path.is_file():
        problems.append(f"missing manifest: {manifest_path}")
    if problems:
        return problems

    # Files on disk: relative path -> (label, split, sha256)
    on_disk: dict[str, tuple[str, str, str]] = {}
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for split in SPLITS:
        for entry in sorted((root / split).iterdir()):
            if entry.is_file():
                problems.append(f"file outside a class folder: {entry}")
                continue
            if entry.name not in CLASSES:
                problems.append(f"unknown class folder: {split}/{entry.name}")
            for f in sorted(entry.iterdir()):
                if not f.is_file():
                    problems.append(f"unexpected nested folder: {f}")
                    continue
                if (issue := check_image(f)) is not None:
                    problems.append(issue)
                else:
                    counts[(split, entry.name)] += 1
                on_disk[f.relative_to(root).as_posix()] = (entry.name, split, sha256_file(f))

    for split in SPLITS:
        for cls in CLASSES:
            n = counts[(split, cls)]
            if n < min_images:
                problems.append(
                    f"too few images: {split}/{cls} has {n} valid image(s) (minimum {min_images})"
                )

    problems += _check_manifest(manifest_path, on_disk)

    hashes = {s: {h: p for p, (_, sp, h) in on_disk.items() if sp == s} for s in SPLITS}
    overlap = sorted(set(hashes["train"]) & set(hashes["eval"]))
    for h in overlap:
        problems.append(
            f"train/eval overlap: {hashes['train'][h]} and {hashes['eval'][h]} are the same image"
        )
    return problems


def _check_manifest(manifest_path: Path, on_disk: dict[str, tuple[str, str, str]]) -> list[str]:
    problems = []
    with open(manifest_path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != MANIFEST_COLUMNS:
            return [f"manifest columns are {reader.fieldnames}, expected {MANIFEST_COLUMNS}"]
        rows = list(reader)
    listed = {}
    for row in rows:
        if row["path"] in listed:
            problems.append(f"manifest lists {row['path']} more than once")
        listed[row["path"]] = row
    for path in sorted(set(listed) - set(on_disk)):
        problems.append(f"manifest mismatch: {path} is in manifest.csv but not on disk")
    for path in sorted(set(on_disk) - set(listed)):
        problems.append(f"manifest mismatch: {path} is on disk but not in manifest.csv")
    for path in sorted(set(listed) & set(on_disk)):
        row, (label, split, digest) = listed[path], on_disk[path]
        if row["sha256"] != digest:
            problems.append(f"manifest mismatch: sha256 of {path} does not match the file")
        if row["label"] != label or row["split"] != split:
            problems.append(
                f"manifest mismatch: {path} is listed as {row['split']}/{row['label']}"
                f" but stored in {split}/{label}"
            )
    return problems


def summary(root: Path) -> str:
    root = Path(root)
    version_file = root / "VERSION"
    version = version_file.read_text().strip() if version_file.is_file() else "unknown"
    with open(root / "manifest.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    n = {s: sum(r["split"] == s for r in rows) for s in SPLITS}
    return (
        f"OK: {root} (version {version}): {n['train']} train + {n['eval']} eval images, "
        f"{len(CLASSES)} classes, data contract satisfied"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a dataset version (data contract).")
    parser.add_argument("root", type=Path, help="dataset folder, e.g. data/realwaste")
    parser.add_argument(
        "--min-images",
        type=int,
        default=int(os.environ.get("MIN_IMAGES_PER_CLASS", DEFAULT_MIN_IMAGES)),
        help="minimum images per class in each split (default: $MIN_IMAGES_PER_CLASS or 20)",
    )
    args = parser.parse_args(argv)
    problems = validate_dataset(args.root, args.min_images)
    if problems:
        print(f"FAILED: {len(problems)} problem(s) in {args.root}:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1
    print(summary(args.root))
    return 0


if __name__ == "__main__":
    sys.exit(main())
