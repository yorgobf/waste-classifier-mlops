"""Rollback: only approved versions can become the champion, and a refusal changes nothing."""

import json

import pytest
from mlflow import MlflowClient

from backend import model_loader
from backend.settings import Settings
from ml import rollback as rb
from ml.registry import get_champion
from tests.conftest import TEST_MODEL_NAME


def approve(*versions: str) -> None:
    client = MlflowClient()
    for v in versions:
        client.set_model_version_tag(TEST_MODEL_NAME, v, "approved", "true")
        client.set_model_version_tag(TEST_MODEL_NAME, v, "dataset_version", f"data-v{v}")


@pytest.fixture
def approved_registry(registry):
    """v1 and v2 both passed the promotion gates; v2 is the champion (the state after data-v2)."""
    approve("1", "2")
    MlflowClient().set_registered_model_alias(TEST_MODEL_NAME, "champion", "2")
    return registry


def test_rollback_to_approved_version(approved_registry):
    r = rb.rollback(TEST_MODEL_NAME, "1", reason="v2 misclassifies glass")
    assert (r.previous_version, r.version, r.changed) == ("2", "1", True)
    assert r.dataset_version == "data-v1"
    assert get_champion(TEST_MODEL_NAME) == "1"

    # The app resolves the alias at startup, so a restart now serves version 1.
    assert model_loader.resolve_model(Settings(model_name=TEST_MODEL_NAME)).version == "1"

    tags = MlflowClient().get_model_version(TEST_MODEL_NAME, "1").tags
    assert tags["rolled_back_from"] == "2"
    assert tags["rollback_reason"] == "v2 misclassifies glass"
    assert "rolled_back_at" in tags


def test_roll_forward_again(approved_registry):
    rb.rollback(TEST_MODEL_NAME, 1)
    r = rb.rollback(TEST_MODEL_NAME, 2)
    assert (r.previous_version, r.version) == ("1", "2")
    assert get_champion(TEST_MODEL_NAME) == "2"
    tags = MlflowClient().get_model_version(TEST_MODEL_NAME, "2").tags
    assert tags["rollback_reason"] == "(none given)"


def test_rollback_to_current_champion_is_a_no_op(approved_registry):
    r = rb.rollback(TEST_MODEL_NAME, "2")
    assert r.changed is False and r.previous_version == "2"
    assert "rolled_back_at" not in MlflowClient().get_model_version(TEST_MODEL_NAME, "2").tags


def test_refuses_unapproved_version(registry):
    # In the plain registry fixture neither version carries approved=true.
    with pytest.raises(rb.RollbackRefused, match="not tagged approved=true"):
        rb.rollback(TEST_MODEL_NAME, "2")
    assert get_champion(TEST_MODEL_NAME) == "1"


@pytest.mark.parametrize("value", ["false", "True", "yes", ""])
def test_approved_tag_must_be_exactly_true(registry, value):
    MlflowClient().set_model_version_tag(TEST_MODEL_NAME, "2", "approved", value)
    with pytest.raises(rb.RollbackRefused):
        rb.rollback(TEST_MODEL_NAME, "2")
    assert get_champion(TEST_MODEL_NAME) == "1"


def test_refuses_missing_version(approved_registry):
    with pytest.raises(rb.RollbackRefused, match="no version 99"):
        rb.rollback(TEST_MODEL_NAME, "99")
    assert get_champion(TEST_MODEL_NAME) == "2"


def test_refuses_missing_model(mlflow_local):
    with pytest.raises(rb.RollbackRefused, match="no version 1"):
        rb.rollback("does-not-exist", "1")


@pytest.mark.parametrize("bad", ["v1", "", "1.0", "-1", "1; rm -rf /", "champion"])
def test_refuses_non_numeric_version(approved_registry, bad):
    with pytest.raises(rb.RollbackRefused, match="must be a number"):
        rb.rollback(TEST_MODEL_NAME, bad)
    assert get_champion(TEST_MODEL_NAME) == "2"


def test_other_alias_is_independent(approved_registry):
    rb.rollback(TEST_MODEL_NAME, "1", alias="staging")
    assert get_champion(TEST_MODEL_NAME, "staging") == "1"
    assert get_champion(TEST_MODEL_NAME) == "2"  # champion untouched


def test_cli_success_writes_json_and_summary(approved_registry, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MODEL_NAME", TEST_MODEL_NAME)
    monkeypatch.setenv("MODEL_ALIAS", "champion")
    out, summary = tmp_path / "rollback.json", tmp_path / "summary.md"
    code = rb.main(["--version", "1", "--reason", "demo", "--output", str(out),
                    "--summary", str(summary)])
    assert code == 0
    data = json.loads(out.read_text())
    assert data["version"] == "1" and data["previous_version"] == "2" and data["changed"]
    assert json.loads(capsys.readouterr().out) == data
    assert "version 2 → **1**" in summary.read_text(encoding="utf-8")
    assert get_champion(TEST_MODEL_NAME) == "1"


def test_cli_refusal_exits_1(registry, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MODEL_NAME", TEST_MODEL_NAME)
    summary = tmp_path / "summary.md"
    assert rb.main(["--version", "2", "--summary", str(summary)]) == 1
    assert "Rollback refused" in capsys.readouterr().err
    assert "registry was not changed" in summary.read_text(encoding="utf-8")
    assert get_champion(TEST_MODEL_NAME) == "1"
