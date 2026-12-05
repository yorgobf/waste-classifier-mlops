"""Tests for ml.validate_data: a clean dataset passes, each contract violation is reported."""

import csv
import shutil

import pytest
from PIL import Image

from ml import make_splits as ms
from ml import validate_data as vd

MIN = 3  # the synthetic dataset is small, so use a low per-class minimum


@pytest.fixture(scope="module")
def clean_template(raw_dir, tmp_path_factory):
    out = tmp_path_factory.mktemp("clean") / "realwaste"
    listing, _ = ms.list_raw_images(raw_dir)
    ms.write_dataset(ms.build_plan(listing, "v2"), out, "v2", size=64)
    return out


@pytest.fixture
def dataset(clean_template, tmp_path):
    """A fresh, writable copy of a clean dataset for each test."""
    return shutil.copytree(clean_template, tmp_path / "realwaste")


def read_rows(root):
    with open(root / "manifest.csv", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(root, rows):
    with open(root / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=vd.MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def add_to_manifest(root, path):
    rows = read_rows(root)
    rel = path.relative_to(root).as_posix()
    split, label, _ = rel.split("/")
    rows.append({"path": rel, "label": label, "sha256": ms.sha256_file(path), "split": split})
    write_rows(root, rows)


def assert_fails_with(root, text, min_images=MIN):
    problems = vd.validate_dataset(root, min_images)
    assert any(text in p for p in problems), problems
    return problems


def test_clean_dataset_passes(dataset):
    assert vd.validate_dataset(dataset, MIN) == []


def test_cli_success_and_failure_exit_codes(dataset, capsys):
    assert vd.main([str(dataset), "--min-images", str(MIN)]) == 0
    assert "OK" in capsys.readouterr().out
    assert vd.main([str(dataset), "--min-images", "10000"]) == 1
    assert "FAILED" in capsys.readouterr().err


def test_corrupt_image_fails(dataset):
    path = dataset / "train" / "Glass" / "corrupt.jpg"
    path.write_bytes(b"\xff\xd8\xff\xe0 not really a jpeg")
    add_to_manifest(dataset, path)
    problems = assert_fails_with(dataset, "cannot decode image")
    assert len(problems) == 1


def test_too_small_image_fails(dataset):
    path = dataset / "train" / "Glass" / "tiny.jpg"
    Image.new("RGB", (10, 10)).save(path)
    add_to_manifest(dataset, path)
    assert_fails_with(dataset, "image too small")


def test_unknown_class_folder_fails(dataset):
    folder = dataset / "train" / "Batteries"
    folder.mkdir()
    path = folder / "battery.jpg"
    Image.new("RGB", (64, 64), "red").save(path)
    add_to_manifest(dataset, path)
    problems = assert_fails_with(dataset, "unknown class folder: train/Batteries")
    assert len(problems) == 1


def test_too_few_images_in_a_class_fails(dataset):
    keep = 1
    for path in sorted((dataset / "eval" / "Metal").iterdir())[keep:]:
        path.unlink()
    write_rows(dataset, [r for r in read_rows(dataset) if (dataset / r["path"]).exists()])
    problems = assert_fails_with(dataset, "too few images: eval/Metal has 1")
    assert len(problems) == 1


def test_train_eval_overlap_fails(dataset):
    eval_img = next((dataset / "eval" / "Paper").iterdir())
    leaked = dataset / "train" / "Paper" / "leaked.jpg"
    shutil.copy(eval_img, leaked)
    add_to_manifest(dataset, leaked)
    problems = assert_fails_with(dataset, "train/eval overlap")
    assert len(problems) == 1


def test_file_missing_from_manifest_fails(dataset):
    rows = read_rows(dataset)
    write_rows(dataset, rows[1:])
    assert_fails_with(dataset, f"{rows[0]['path']} is on disk but not in manifest.csv")


def test_manifest_entry_missing_on_disk_fails(dataset):
    path = dataset / read_rows(dataset)[0]["path"]
    path.unlink()
    assert_fails_with(dataset, "is in manifest.csv but not on disk")


def test_manifest_hash_mismatch_fails(dataset):
    rows = read_rows(dataset)
    rows[0]["sha256"] = "0" * 64
    write_rows(dataset, rows)
    assert_fails_with(dataset, "sha256 of")


def test_manifest_label_mismatch_fails(dataset):
    rows = read_rows(dataset)
    rows[0]["label"] = "Vegetation" if rows[0]["label"] != "Vegetation" else "Glass"
    write_rows(dataset, rows)
    assert_fails_with(dataset, "is listed as")


def test_missing_manifest_fails(dataset):
    (dataset / "manifest.csv").unlink()
    assert_fails_with(dataset, "missing manifest")


def test_broken_version_fails(raw_dir, tmp_path):
    out = tmp_path / "realwaste"
    listing, _ = ms.list_raw_images(raw_dir)
    ms.write_dataset(ms.build_plan(listing, "broken"), out, "broken", size=64)
    problems = vd.validate_dataset(out, MIN)
    assert any("cannot decode image" in p for p in problems)
    assert any("unknown class folder: train/Batteries" in p for p in problems)
