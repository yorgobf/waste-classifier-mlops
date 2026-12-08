"""Continuous training (ml.ct) against a local MLflow registry.

Most tests replace training with a fake that logs a tiny model with a chosen eval macro-F1, so
every promotion path runs in seconds. They follow the final demo: initial release on v1, v2
promoted, v2-bad rejected, and a rerun on the same data skipped.
"""

import json

import mlflow
import mlflow.pytorch
import pytest
from mlflow import MlflowClient

from ml import ct
from ml.config import Gates
from tests.conftest import tiny_model

NAME = "ct-test-model"
GATES = Gates(quality_floor=0.80, min_improvement=0.02, retrain_drop_threshold=0.05)


def fake_trainer(f1: float, dataset_version: str, calls: list | None = None):
    """A train_fn that logs a tiny model run with the given eval macro-F1 (like ml.train does)."""

    def train_fn():
        if calls is not None:
            calls.append(dataset_version)
        with mlflow.start_run() as run:
            mlflow.set_tag("dataset_version", dataset_version)
            mlflow.log_metric("eval_macro_f1", f1)
            mlflow.pytorch.log_model(tiny_model(), "model", pip_requirements=["torch"])
        return run.info.run_id, f1

    return train_fn


def logged_score(uri: str) -> float:
    """A score_fn that 're-scores' a registered model as the F1 logged when it was trained."""
    client = MlflowClient()
    name, version = uri.removeprefix("models:/").split("/")
    run_id = client.get_model_version(name, version).run_id
    return client.get_run(run_id).data.metrics["eval_macro_f1"]


def no_training():
    raise AssertionError("training must not run")


def run(dataset_version, f1=None, score_fn=logged_score, **kwargs):
    train_fn = fake_trainer(f1, dataset_version) if f1 is not None else no_training
    return ct.run_ct(
        dataset_version=dataset_version,
        model_name=NAME,
        gates=GATES,
        train_fn=train_fn,
        score_fn=score_fn,
        client=MlflowClient(),
        **kwargs,
    )


def champion_version():
    from ml.registry import get_champion

    return get_champion(NAME)


def registered_versions() -> list[str]:
    return sorted(str(mv.version) for mv in MlflowClient().search_model_versions(f"name='{NAME}'"))


# --- the demo sequence ---


def test_initial_release(mlflow_local):
    r = run("v1", f1=0.82)
    assert r.decision == ct.PROMOTED
    assert "initial release" in r.reason
    assert r.champion_version is None and r.new_version == "1"
    assert champion_version() == "1"

    client = MlflowClient()
    tags = client.get_model_version(NAME, "1").tags
    assert tags["approved"] == "true"
    assert tags["dataset_version"] == "v1"
    assert tags["eval_macro_f1"] == "0.8200"
    run_tags = client.get_run(r.candidate_run_id).data.tags
    assert run_tags["ct_decision"] == "promoted"
    assert run_tags["ct_champion_version"] == "none"


def test_initial_release_below_floor_is_not_registered(mlflow_local):
    r = run("v1", f1=0.70)
    assert r.decision == ct.REJECTED
    assert "floor" in r.reason
    assert champion_version() is None
    assert registered_versions() == []


def test_new_data_better_model_is_promoted(mlflow_local):
    run("v1", f1=0.82)
    r = run("v2", f1=0.86)
    assert r.decision == ct.PROMOTED
    assert "dataset changed" in r.retrain_reason
    assert (r.champion_version, r.champion_f1) == ("1", pytest.approx(0.82))
    assert r.new_version == "2"
    assert champion_version() == "2"


def test_bad_data_keeps_champion(mlflow_local):
    run("v1", f1=0.82)
    run("v2", f1=0.86)
    r = run("v2-bad", f1=0.55)
    assert r.decision == ct.REJECTED
    assert r.serving_version == "2"
    assert champion_version() == "2"
    assert registered_versions() == ["1", "2"]  # the rejected candidate is not registered
    tags = MlflowClient().get_run(r.candidate_run_id).data.tags
    assert tags["ct_decision"] == "rejected"
    assert "floor" in tags["ct_reason"]


def test_small_gain_keeps_champion(mlflow_local):
    run("v1", f1=0.82)
    r = run("v2", f1=0.83)
    assert r.decision == ct.REJECTED
    assert "less than the required" in r.reason
    assert champion_version() == "1"


def test_same_data_is_skipped(mlflow_local):
    run("v1", f1=0.82)
    r = run("v1")  # no_training: the rule must stop before training
    assert r.decision == ct.SKIPPED
    assert "up to date" in r.reason
    assert r.serving_version == "1"


# --- the retraining rule ---


def test_degraded_champion_is_retrained(mlflow_local):
    run("v1", f1=0.82)
    r = run("v1", f1=0.85, score_fn=lambda uri: 0.70)  # re-scores 0.12 below its logged 0.82
    assert "degraded" in r.retrain_reason
    assert r.decision == ct.PROMOTED  # 0.85 beats the champion's CURRENT 0.70


def test_force_retrains(mlflow_local):
    run("v1", f1=0.82)
    r = run("v1", f1=0.84, force=True)
    assert "forced" in r.retrain_reason
    assert r.decision == ct.PROMOTED


def test_champion_without_dataset_tag_is_retrained(mlflow_local):
    client = MlflowClient()
    with mlflow.start_run() as untagged:
        mlflow.log_metric("eval_macro_f1", 0.82)
        mlflow.pytorch.log_model(
            tiny_model(), "model", registered_model_name=NAME, pip_requirements=["torch"]
        )
    client.set_registered_model_alias(NAME, "champion", "1")
    assert untagged.info.run_id

    r = run("v1", f1=0.85)
    assert "dataset changed" in r.retrain_reason
    assert r.champion_dataset_version is None


def test_github_run_is_linked(mlflow_local, monkeypatch):
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
    monkeypatch.setenv("GITHUB_REPOSITORY", "org/repo")
    monkeypatch.setenv("GITHUB_RUN_ID", "42")
    r = run("v1", f1=0.82)
    tags = MlflowClient().get_run(r.candidate_run_id).data.tags
    assert tags["ct_github_run"] == "https://github.com/org/repo/actions/runs/42"


# --- reporting ---


def test_summary_markdown(mlflow_local):
    run("v1", f1=0.82)
    md = ct.summary_markdown(run("v2-bad", f1=0.55))
    assert "Continuous training: rejected" in md
    assert "`v2-bad`" in md
    assert "version 1 (trained on `v1`)" in md
    assert "0.5500" in md


# --- end to end through the CLI, with real (tiny) training ---


def test_cli_end_to_end(tiny_dataset, mlflow_local, monkeypatch, tmp_path):
    monkeypatch.setenv("QUALITY_FLOOR", "0")  # a 1-epoch random model can't reach 0.80
    monkeypatch.setenv("MIN_IMPROVEMENT", "0.02")
    out, summary = tmp_path / "ct.json", tmp_path / "summary.md"
    train_args = ["--", "--epochs", "1", "--batch-size", "16", "--weights", "none"]
    common = ["--data-dir", str(tiny_dataset), "--model-name", NAME, "--num-workers", "0"]

    assert ct.main([*common, "--output", str(out), "--summary", str(summary), *train_args]) == 0
    first = json.loads(out.read_text())
    assert first["decision"] == "promoted"
    assert first["dataset_version"] == "v2"
    assert first["serving_version"] == first["new_version"] == "1"
    assert "Continuous training: promoted" in summary.read_text()
    run_tags = MlflowClient().get_run(first["candidate_run_id"]).data.tags
    assert run_tags["dataset_version"] == "v2"  # logged by ml.train itself

    # Same data again: the retraining rule says no, nothing is trained.
    assert ct.main([*common, "--output", str(out), *train_args]) == 0
    second = json.loads(out.read_text())
    assert second["decision"] == "skipped"
    assert second["champion_f1"] == pytest.approx(first["candidate_f1"])  # re-scored, same data


def test_cli_requires_pulled_data(tmp_path, mlflow_local):
    with pytest.raises(SystemExit, match="VERSION"):
        ct.main(["--data-dir", str(tmp_path / "missing"), "--model-name", NAME])
