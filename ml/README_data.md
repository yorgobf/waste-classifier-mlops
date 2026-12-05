# Data

## Source and license

- **Dataset:** RealWaste, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/908/realwaste
- **License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Citation:** Single, S., Iranmanesh, S., & Raad, R. (2023). RealWaste [Dataset]. UCI Machine Learning
  Repository.
- **Downloaded:** 2026-12-05 (`realwaste.zip`, 688 MB, 4,752 images)
- **Raw content:** 9 class folders of 524×524 RGB JPEGs: photos of waste on a landfill conveyor.

| Class | Raw images | Bin |
|---|---:|---|
| Cardboard | 461 | recycling |
| Food Organics | 411 | compost |
| Glass | 420 | recycling |
| Metal | 790 | recycling |
| Miscellaneous Trash | 495 | landfill |
| Paper | 500 | recycling |
| Plastic | 921 | recycling |
| Textile Trash | 318 | landfill |
| Vegetation | 436 | compost |
| **Total** | **4,752** | |

The raw download is kept **outside the repo** (its location is set with `RAW_DATA_DIR` in `.env`). Only the
processed versions below are tracked, with DVC.

## Preprocessing

`ml/make_splits.py` turns the raw folders into a dataset version:

- **Duplicates:** exact duplicate files (same bytes) are dropped before splitting, so an image can never be in
  both train and eval. RealWaste has **0** duplicates.
- **Resize:** every image is resized to **256×256** (bicubic) and saved as **JPEG quality 95**. That shrinks the
  data from 666 MB to about 145 MB per version. It's still above the 224 px the model uses, so training
  augmentation (random crops) has room to work. Model-time transforms (crop, normalize) live in
  `waste/preprocessing.py`, not here.
- **Output layout** (`data/realwaste/`):
  ```
  train/<Class>/<file>.jpg
  eval/<Class>/<file>.jpg
  manifest.csv   # path, label, sha256, split
  VERSION        # version name
  ```

## Split design

All randomness uses **seed 42** and is **stratified per class**, so each split keeps the class proportions.

1. **Held-out eval set first:** 15% of each class (712 images). It depends only on the raw files and the seed,
   so it is **identical in every version**. Models trained on different versions are scored on exactly the
   same images, which keeps the promotion comparison fair. The eval set is never used for training,
   validation or early stopping.
2. **Training pool:** the remaining 85% (4,040 images). It is shuffled once per class with a fixed seed.
   - **v1** = the first 60% of each class's shuffled pool (2,424 images).
   - **v2** = the whole pool (4,040 images).
   - Because v1 is a prefix of the same shuffled list, **v1 ⊂ v2**.

## Versions

| Version | What it is | Purpose |
|---|---|---|
| **v1** | 60% of the training pool | Initial release (first champion) |
| **v2** | Whole training pool: +1,616 labeled training images (+67%) over v1, same eval set | A retrain on more data that should beat v1 and get promoted |
| **v2-bad** | v2 with **30%** of the training labels (1,212 images) moved to a random wrong class. Eval is clean. | A candidate that fails its gates, so the "champion kept" demo works. It passes validation, because label noise is invisible to the data contract. |
| **broken** | v2 + one corrupt `.jpg` in `train/Cardboard/` + an unknown class folder `train/Batteries/` (5 images) | Fails `validate_data.py`, so the training workflow stops before any training |

**v1 → v2:** the eval set is unchanged and every v1 training image is still in v2. The only change is 1,616
more labeled training images, spread across all classes in the same proportions.

| Version | Git tag | Commit | DVC md5 | Train | Eval | Validation |
|---|---|---|---|---:|---:|---|
| v1 | `data-v1` | `4d432cb` | `7c62cc1de8d88a2bd257d8747d000f2d.dir` | 2,424 | 712 | passes |
| v2 | `data-v2` | `befbee6` | `89d45d1d98b1881263dbdcb26f27c684.dir` | 4,040 | 712 | passes |
| v2-bad | `data-v2-bad` | `b1adb3a` | `c4db6b29bf569250ac86a690337c2cc5.dir` | 4,040 | 712 | passes (labels are wrong) |
| broken | `data-broken` | `aa7fbaa` | `bf697328a35ddc689b12c84c21755aee.dir` | 4,046 | 712 | **fails** |

Per-class counts (v2-bad has the same images as v2, but with shuffled labels):

| Class | v1 train | v2 train | eval |
|---|---:|---:|---:|
| Cardboard | 235 | 392 | 69 |
| Food Organics | 209 | 349 | 62 |
| Glass | 214 | 357 | 63 |
| Metal | 403 | 672 | 118 |
| Miscellaneous Trash | 253 | 421 | 74 |
| Paper | 255 | 425 | 75 |
| Plastic | 470 | 783 | 138 |
| Textile Trash | 162 | 270 | 48 |
| Vegetation | 223 | 371 | 65 |
| **Total** | **2,424** | **4,040** | **712** |

The branch's latest commit points to **v2**.

## How versioning works

- **Git** stores `data/realwaste.dvc`, a small text file holding the md5 of the whole folder. Each tag
  (`data-v1`, …) marks the commit where that pointer was set.
- **Azure Blob** (`azure://dvcstore/realwaste`) stores the actual files, each under its own content hash.
  Files shared between versions are stored once: v2 uploaded only the 1,616 new images, and v2-bad only 3
  small files.

## How to get a version

Prerequisites: `pip install -r requirements-train.txt`, and the Azure connection string set once (it's written
to the git-ignored `.dvc/config.local`):

```bash
dvc remote modify --local azure connection_string '<connection string>'
```

Then:

```bash
git checkout data-v2 -- data/realwaste.dvc   # take that version's pointer file
dvc pull                                     # download the files it points to into data/realwaste/
```

To go back to the branch's version: `git checkout HEAD -- data/realwaste.dvc && dvc checkout`.

## How to validate

```bash
python -m ml.validate_data data/realwaste            # exit code 0 = OK, 1 = problems listed
python -m ml.validate_data data/realwaste --min-images 50
```

The data contract checks that:
- every image decodes as RGB and is at least 64×64
- every class folder is one of the 9 classes
- each class has at least `MIN_IMAGES_PER_CLASS` (default 20) images in train and in eval
- `manifest.csv` matches the files on disk, including sha256 hashes
- no image (by sha256) is in both train and eval

## How to rebuild a version from the raw data

```bash
python -m ml.make_splits --version v2     # v1 | v2 | v2-bad | broken; raw dir from $RAW_DATA_DIR
```

This is deterministic: rebuilding v2 gives the same md5 as the `data-v2` tag (checked on 2026-12-05).
