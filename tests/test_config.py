"""Tests for ml.config: gate defaults, env overrides, and the retraining rule."""

import pytest

from ml.config import Gates, load_gates, should_retrain


def test_defaults(monkeypatch):
    for var in ("QUALITY_FLOOR", "MIN_IMPROVEMENT", "RETRAIN_DROP_THRESHOLD"):
        monkeypatch.delenv(var, raising=False)
    assert load_gates() == Gates(0.80, 0.02, 0.05)


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("QUALITY_FLOOR", "0.7")
    monkeypatch.setenv("MIN_IMPROVEMENT", "0.01")
    monkeypatch.setenv("RETRAIN_DROP_THRESHOLD", "")  # empty -> default
    assert load_gates() == Gates(0.7, 0.01, 0.05)


def test_out_of_range_is_rejected(monkeypatch):
    monkeypatch.setenv("QUALITY_FLOOR", "80")
    with pytest.raises(ValueError, match="QUALITY_FLOOR"):
        load_gates()


@pytest.mark.parametrize(
    ("selected", "champ_version", "logged", "current", "expected", "reason"),
    [
        ("v1", None, None, None, True, "initial release"),
        ("v2", "v1", 0.86, 0.86, True, "dataset changed"),
        ("v1", "v1", 0.86, 0.80, True, "degraded"),
        ("v1", "v1", 0.86, 0.82, False, "up to date"),  # dropped 0.04 <= 0.05
        ("v1", "v1", 0.86, None, False, "up to date"),
    ],
)
def test_should_retrain(selected, champ_version, logged, current, expected, reason):
    retrain, why = should_retrain(selected, champ_version, logged, current, 0.05)
    assert retrain is expected
    assert reason in why
