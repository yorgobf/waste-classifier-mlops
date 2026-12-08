"""Tests for waste.labels: the class list, index mapping and bin mapping."""

import pytest

from waste import labels


def test_nine_unique_classes():
    assert labels.NUM_CLASSES == 9
    assert len(set(labels.CLASSES)) == 9


def test_class_names_match_dataset_folders():
    assert set(labels.CLASSES) == {
        "Cardboard",
        "Food Organics",
        "Glass",
        "Metal",
        "Miscellaneous Trash",
        "Paper",
        "Plastic",
        "Textile Trash",
        "Vegetation",
    }


def test_indices_are_contiguous_from_zero():
    assert sorted(labels.CLASS_TO_IDX.values()) == list(range(labels.NUM_CLASSES))


@pytest.mark.parametrize("name", labels.CLASSES)
def test_class_index_round_trip(name):
    assert labels.index_to_class(labels.class_to_index(name)) == name


@pytest.mark.parametrize("index", range(9))
def test_index_class_round_trip(index):
    assert labels.class_to_index(labels.index_to_class(index)) == index


def test_every_class_has_a_valid_bin():
    assert set(labels.CLASS_TO_BIN) == set(labels.CLASSES)
    for name in labels.CLASSES:
        assert labels.bin_for(name) in labels.BINS


def test_bin_assignments():
    by_bin = {b: {c for c, cb in labels.CLASS_TO_BIN.items() if cb == b} for b in labels.BINS}
    assert by_bin["recycling"] == {"Cardboard", "Glass", "Metal", "Paper", "Plastic"}
    assert by_bin["compost"] == {"Food Organics", "Vegetation"}
    assert by_bin["landfill"] == {"Miscellaneous Trash", "Textile Trash"}


def test_unknown_class_raises():
    with pytest.raises(KeyError):
        labels.class_to_index("Batteries")
    with pytest.raises(KeyError):
        labels.index_to_class(9)
