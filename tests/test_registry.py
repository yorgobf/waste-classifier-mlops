"""Tests for ml.registry against a local file-based MLflow registry."""

import pytest
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from ml import registry


@pytest.fixture
def two_versions(mlflow_local, tmp_path):
    client = MlflowClient()
    client.create_registered_model("demo")
    for _ in range(2):
        client.create_model_version("demo", source=str(tmp_path))
    return client


def test_no_champion_when_model_missing(mlflow_local):
    assert registry.get_champion("does-not-exist") is None


def test_no_champion_when_alias_unset(two_versions):
    assert registry.get_champion("demo") is None


def test_set_and_move_champion(two_versions):
    registry.set_champion("demo", 1)
    assert registry.get_champion("demo") == "1"
    registry.set_champion("demo", "2")  # promote
    assert registry.get_champion("demo") == "2"
    registry.set_champion("demo", 1)  # roll back
    assert registry.get_champion("demo") == "1"


def test_set_champion_unknown_version_fails(two_versions):
    with pytest.raises(MlflowException):
        registry.set_champion("demo", 99)


def test_cli(two_versions, capsys):
    assert registry.main(["champion", "demo"]) == 0
    assert capsys.readouterr().out.strip() == "none"
    registry.main(["set-champion", "demo", "2"])
    registry.main(["champion", "demo"])
    assert capsys.readouterr().out.strip().endswith("2")
