"""Build one dataset version from the raw RealWaste download.

Usage:
    python -m ml.make_splits --version v1          # raw dir from $RAW_DATA_DIR
    python -m ml.make_splits --version v2 --raw-dir ~/datasets/realwaste-raw/RealWaste

Output layout (``--out-dir``, default ``data/realwaste``; wiped first):
    train/<Class>/<file>.jpg
    eval/<Class>/<file>.jpg
    manifest.csv   (path, label, sha256, split)
    VERSION        (the version name)

Split design (seed 42, stratified per class):
1. The held-out eval set (15% of each class) is split off FIRST. It depends only on the raw
   data and the seed, so it is identical in every version.
2. The rest is the training pool. v1 = 60% of the pool per class; v2 = the whole pool. The
   pool is shuffled once with a fixed seed and v1 takes a prefix, so v1 train is a subset of v2.
3. v2-bad = v2 with 30% of the training images moved to a random wrong class (eval stays clean).
4. broken = v2 plus one corrupt .jpg and an unknown ``train/Batteries/`` folder.

Every image is resized to SIZE x SIZE (256) and saved as JPEG quality 95. Exact duplicate
raw files (same bytes) are dropped before splitting, so no image can land in both splits.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import random
import shutil
import sys
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from PIL import Image

from waste.labels import CLASSES

VERSIONS = ("v1", "v2", "v2-bad", "broken")
DEFAULT_SEED = 42
EVAL_FRACTION = 0.15
V1_FRACTION = 0.60
BAD_LABEL_FRACTION = 0.30
IMAGE_SIZE = 256
JPEG_QUALITY = 95
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
UNKNOWN_CLASS = "Batteries"  # used by the "broken" version
N_UNKNOWN_IMAGES = 5


@dataclass(frozen=True)
class Item:
    """One image in a dataset version."""

    src: Path  # raw source file
    true_label: str  # label from the raw folder
    label: str  # label written to this version (differs from true_label only in v2-bad)
    split: str  # "train" or "eval"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rng(seed: int, *parts: str) -> random.Random:
    """A deterministic RNG per (seed, purpose, class), independent of iteration order."""
    return random.Random(":".join([str(seed), *parts]))


def list_raw_images(raw_dir: Path) -> tuple[dict[str, list[Path]], int]:
    """Return {class: sorted image paths} for the 9 known classes, and the number of duplicates
    dropped. Folders that are not in CLASSES are ignored; a missing class is an error."""
    raw_dir = Path(raw_dir)
    missing = [c for c in CLASSES if not (raw_dir / c).is_dir()]
    if missing:
        raise FileNotFoundError(f"class folders missing in {raw_dir}: {missing}")
    seen: set[str] = set()
    dropped = 0
    by_class: dict[str, list[Path]] = {}
    for cls in CLASSES:
        files = sorted(
            p
            for p in (raw_dir / cls).iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        kept = []
        for p in files:
            digest = sha256_file(p)
            if digest in seen:
                dropped += 1
                continue
            seen.add(digest)
            kept.append(p)
        by_class[cls] = kept
    return by_class, dropped


def split_eval(
    by_class: dict[str, list[Path]], seed: int = DEFAULT_SEED, fraction: float = EVAL_FRACTION
) -> tuple[dict[str, list[Path]], dict[str, list[Path]]]:
    """Split each class into (eval, pool). Depends only on the files and the seed."""
    eval_set, pool = {}, {}
    for cls, files in by_class.items():
        shuffled = sorted(files)
        _rng(seed, "eval", cls).shuffle(shuffled)
        n_eval = max(1, round(len(shuffled) * fraction))
        eval_set[cls] = sorted(shuffled[:n_eval])
        pool[cls] = shuffled[n_eval:]
    return eval_set, pool


def select_train(
    pool: dict[str, list[Path]], version: str, seed: int = DEFAULT_SEED
) -> dict[str, list[Path]]:
    """Pick the training images for a version. v1 is a per-class prefix of the shuffled pool,
    so it is always a subset of v2 (= the whole pool)."""
    train = {}
    for cls, files in pool.items():
        shuffled = sorted(files)
        _rng(seed, "pool", cls).shuffle(shuffled)
        if version == "v1":
            shuffled = shuffled[: round(len(shuffled) * V1_FRACTION)]
        train[cls] = sorted(shuffled)
    return train


def corrupt_labels(
    items: list[Item], seed: int = DEFAULT_SEED, fraction: float = BAD_LABEL_FRACTION
) -> list[Item]:
    """Move `fraction` of the TRAIN items to a random wrong class. Eval items are untouched."""
    rng = _rng(seed, "bad-labels")
    train_idx = [i for i, it in enumerate(items) if it.split == "train"]
    chosen = set(rng.sample(train_idx, round(len(train_idx) * fraction)))
    out = []
    for i, it in enumerate(items):
        if i in chosen:
            wrong = rng.choice([c for c in CLASSES if c != it.true_label])
            it = replace(it, label=wrong)
        out.append(it)
    return out


def build_plan(
    by_class: dict[str, list[Path]], version: str, seed: int = DEFAULT_SEED
) -> list[Item]:
    """Decide which raw image goes where for a version (no files are written)."""
    if version not in VERSIONS:
        raise ValueError(f"unknown version {version!r}, expected one of {VERSIONS}")
    eval_set, pool = split_eval(by_class, seed)
    train = select_train(pool, "v1" if version == "v1" else "v2", seed)
    items = [Item(p, c, c, "eval") for c in CLASSES for p in eval_set[c]]
    items += [Item(p, c, c, "train") for c in CLASSES for p in train[c]]
    if version == "v2-bad":
        items = corrupt_labels(items, seed)
    return items


def _save_resized(src: Path, dest: Path, size: int) -> None:
    with Image.open(src) as img:
        img = img.convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
        img.save(dest, "JPEG", quality=JPEG_QUALITY)


def _add_broken_files(out_dir: Path, seed: int, size: int) -> list[tuple[Path, str, str]]:
    """Add one corrupt JPEG and an unknown class folder; return (path, label, split) rows."""
    added = []
    corrupt = out_dir / "train" / CLASSES[0] / "corrupt_image.jpg"
    corrupt.write_bytes(b"\xff\xd8\xff\xe0 this is not a real JPEG")
    added.append((corrupt, CLASSES[0], "train"))
    unknown_dir = out_dir / "train" / UNKNOWN_CLASS
    unknown_dir.mkdir(parents=True)
    rng = _rng(seed, "broken")
    for i in range(N_UNKNOWN_IMAGES):
        color = tuple(rng.randrange(256) for _ in range(3))
        path = unknown_dir / f"battery_{i}.jpg"
        Image.new("RGB", (size, size), color).save(path, "JPEG", quality=JPEG_QUALITY)
        added.append((path, UNKNOWN_CLASS, "train"))
    return added


def write_dataset(
    items: list[Item],
    out_dir: Path,
    version: str,
    size: int = IMAGE_SIZE,
    seed: int = DEFAULT_SEED,
) -> Path:
    """Wipe `out_dir` and write the images, manifest.csv and VERSION. Returns the manifest path."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    rows: list[tuple[Path, str, str]] = []
    used: set[Path] = set()
    for it in items:
        folder = out_dir / it.split / it.label
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / f"{it.src.stem}.jpg"
        if dest in used:  # same file name from another class (only possible in v2-bad)
            dest = folder / f"{it.true_label.replace(' ', '_')}_{it.src.stem}.jpg"
        used.add(dest)
        _save_resized(it.src, dest, size)
        rows.append((dest, it.label, it.split))

    if version == "broken":
        rows += _add_broken_files(out_dir, seed, size)

    manifest = out_dir / "manifest.csv"
    with open(manifest, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label", "sha256", "split"])
        for path, label, split in sorted(rows, key=lambda r: r[0].relative_to(out_dir).as_posix()):
            writer.writerow([path.relative_to(out_dir).as_posix(), label, sha256_file(path), split])
    (out_dir / "VERSION").write_text(version + "\n")
    return manifest


def count_table(manifest: Path) -> str:
    """Per-class train/eval counts from a manifest, as a printable table."""
    with open(manifest, newline="") as f:
        counts = Counter((r["label"], r["split"]) for r in csv.DictReader(f))
    labels = list(CLASSES) + sorted({lbl for lbl, _ in counts} - set(CLASSES))
    width = max(len(lbl) for lbl in labels) + 2
    lines = [f"{'class':<{width}}{'train':>7}{'eval':>7}"]
    for lbl in labels:
        lines.append(f"{lbl:<{width}}{counts[(lbl, 'train')]:>7}{counts[(lbl, 'eval')]:>7}")
    total_train = sum(v for (_, s), v in counts.items() if s == "train")
    total_eval = sum(v for (_, s), v in counts.items() if s == "eval")
    lines.append(f"{'TOTAL':<{width}}{total_train:>7}{total_eval:>7}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", required=True, choices=VERSIONS)
    parser.add_argument(
        "--raw-dir", default=os.environ.get("RAW_DATA_DIR"), help="default: $RAW_DATA_DIR"
    )
    parser.add_argument("--out-dir", default="data/realwaste")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--size", type=int, default=IMAGE_SIZE)
    args = parser.parse_args(argv)
    if not args.raw_dir:
        parser.error("set RAW_DATA_DIR or pass --raw-dir")

    raw_dir = Path(args.raw_dir).expanduser()
    by_class, dropped = list_raw_images(raw_dir)
    if dropped:
        print(f"dropped {dropped} exact duplicate raw image(s)")
    items = build_plan(by_class, args.version, args.seed)
    manifest = write_dataset(items, Path(args.out_dir), args.version, args.size, args.seed)
    print(f"wrote version {args.version} to {args.out_dir}\n")
    print(count_table(manifest))
    return 0


if __name__ == "__main__":
    sys.exit(main())
