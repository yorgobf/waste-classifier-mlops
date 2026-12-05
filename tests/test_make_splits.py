"""Tests for ml.make_splits: determinism, fixed eval set, subsets, stratification, v2-bad."""

import csv
import shutil

import pytest

from ml import make_splits as ms
from tests.conftest import SYNTHETIC_CLASS_SIZES
from waste.labels import CLASSES

SMALL = 64  # output image size for tests (fast); the real default is 256


@pytest.fixture(scope="module")
def by_class(raw_dir):
    listing, dropped = ms.list_raw_images(raw_dir)
    assert dropped == 0
    return listing


def srcs(items, split):
    return {it.src for it in items if it.split == split}


def labelled(items, split):
    return {(it.src, it.label) for it in items if it.split == split}


def read_manifest(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_plan_is_deterministic(by_class):
    for version in ms.VERSIONS:
        assert ms.build_plan(by_class, version, seed=42) == ms.build_plan(by_class, version, 42)


def test_different_seed_gives_different_split(by_class):
    assert srcs(ms.build_plan(by_class, "v2", 42), "eval") != srcs(
        ms.build_plan(by_class, "v2", 7), "eval"
    )


def test_written_dataset_is_deterministic(by_class, tmp_path):
    items = ms.build_plan(by_class, "v1")
    a = ms.write_dataset(items, tmp_path / "a", "v1", size=SMALL)
    b = ms.write_dataset(items, tmp_path / "b", "v1", size=SMALL)
    assert a.read_text() == b.read_text()


def test_eval_identical_in_every_version(by_class):
    reference = labelled(ms.build_plan(by_class, "v1"), "eval")
    for version in ms.VERSIONS[1:]:
        assert labelled(ms.build_plan(by_class, version), "eval") == reference


def test_v1_train_is_subset_of_v2_train(by_class):
    v1 = srcs(ms.build_plan(by_class, "v1"), "train")
    v2 = srcs(ms.build_plan(by_class, "v2"), "train")
    assert v1 < v2
    assert len(v1) == pytest.approx(0.6 * len(v2), abs=len(CLASSES))


def test_v2_uses_every_image(by_class):
    items = ms.build_plan(by_class, "v2")
    assert len(items) == sum(SYNTHETIC_CLASS_SIZES.values())


@pytest.mark.parametrize("version", ms.VERSIONS)
def test_no_image_in_both_train_and_eval(by_class, version):
    items = ms.build_plan(by_class, version)
    assert not srcs(items, "train") & srcs(items, "eval")


def test_stratification_keeps_class_proportions(by_class):
    items = ms.build_plan(by_class, "v1")
    pool_sizes = {}
    for cls, n in SYNTHETIC_CLASS_SIZES.items():
        n_eval = sum(1 for it in items if it.split == "eval" and it.true_label == cls)
        assert n_eval / n == pytest.approx(ms.EVAL_FRACTION, abs=1 / n)
        pool_sizes[cls] = n - n_eval
    for cls, pool in pool_sizes.items():
        n_train = sum(1 for it in items if it.split == "train" and it.true_label == cls)
        assert n_train / pool == pytest.approx(ms.V1_FRACTION, abs=1 / pool)


def test_v2_bad_moves_about_30_percent_of_train_labels(by_class):
    v2 = ms.build_plan(by_class, "v2")
    bad = ms.build_plan(by_class, "v2-bad")
    assert [it.src for it in bad] == [it.src for it in v2]  # same images
    train = [it for it in bad if it.split == "train"]
    moved = [it for it in train if it.label != it.true_label]
    assert len(moved) / len(train) == pytest.approx(0.30, abs=0.01)
    assert all(it.label in CLASSES for it in moved)
    assert labelled(bad, "eval") == labelled(v2, "eval")
    assert all(it.label == it.true_label for it in bad if it.split == "eval")


def test_write_dataset_layout_and_manifest(by_class, tmp_path):
    out = tmp_path / "realwaste"
    (out / "stale").mkdir(parents=True)  # must be wiped
    manifest = ms.write_dataset(ms.build_plan(by_class, "v1"), out, "v1", size=SMALL)
    assert not (out / "stale").exists()
    assert (out / "VERSION").read_text().strip() == "v1"
    rows = read_manifest(manifest)
    assert list(rows[0]) == ["path", "label", "sha256", "split"]
    files = {p.relative_to(out).as_posix() for p in out.glob("*/*/*.jpg")}
    assert {r["path"] for r in rows} == files
    for r in rows:
        split, label, _ = r["path"].split("/")
        assert (split, label) == (r["split"], r["label"])
        assert ms.sha256_file(out / r["path"]) == r["sha256"]
    train_hashes = {r["sha256"] for r in rows if r["split"] == "train"}
    eval_hashes = {r["sha256"] for r in rows if r["split"] == "eval"}
    assert not train_hashes & eval_hashes


def test_images_are_resized(by_class, tmp_path):
    from PIL import Image

    out = tmp_path / "realwaste"
    ms.write_dataset(ms.build_plan(by_class, "v1")[:3], out, "v1", size=SMALL)
    for p in out.glob("*/*/*.jpg"):
        with Image.open(p) as img:
            assert img.size == (SMALL, SMALL)
            assert img.format == "JPEG"


def test_broken_adds_corrupt_file_and_unknown_class(by_class, tmp_path):
    out = tmp_path / "realwaste"
    ms.write_dataset(ms.build_plan(by_class, "broken"), out, "broken", size=SMALL)
    assert len(list((out / "train" / ms.UNKNOWN_CLASS).glob("*.jpg"))) == ms.N_UNKNOWN_IMAGES
    assert (out / "train" / CLASSES[0] / "corrupt_image.jpg").is_file()


def test_exact_duplicates_are_dropped(raw_dir, tmp_path):
    raw = tmp_path / "raw"
    shutil.copytree(raw_dir, raw)
    original = raw / "Glass" / "Glass_1.jpg"
    shutil.copy(original, raw / "Metal" / "copy_of_glass.jpg")
    listing, dropped = ms.list_raw_images(raw)
    assert dropped == 1
    assert sum(len(v) for v in listing.values()) == sum(SYNTHETIC_CLASS_SIZES.values())


def test_missing_class_folder_is_an_error(raw_dir, tmp_path):
    raw = tmp_path / "raw"
    shutil.copytree(raw_dir, raw)
    shutil.rmtree(raw / "Paper")
    with pytest.raises(FileNotFoundError, match="Paper"):
        ms.list_raw_images(raw)


def test_unknown_version_is_rejected(by_class):
    with pytest.raises(ValueError, match="unknown version"):
        ms.build_plan(by_class, "v3")


def test_cli_writes_version(raw_dir, tmp_path, capsys):
    out = tmp_path / "realwaste"
    code = ms.main(
        ["--version", "v1", "--raw-dir", str(raw_dir), "--out-dir", str(out), "--size", str(SMALL)]
    )
    assert code == 0
    assert (out / "manifest.csv").is_file()
    assert "TOTAL" in capsys.readouterr().out
