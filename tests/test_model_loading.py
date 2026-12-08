"""Model resolution and loading: the alias decides which version is served, and /ready is honest."""

import threading

import pytest
from fastapi.testclient import TestClient
from mlflow.exceptions import MlflowException

from backend import model_loader
from backend.main import create_app
from backend.settings import Settings
from tests.conftest import TEST_MODEL_NAME, image_bytes, tiny_model, wait_ready

SETTINGS = Settings(model_name=TEST_MODEL_NAME)


def test_resolves_alias_not_latest(registry):
    info = model_loader.resolve_model(SETTINGS)
    assert info.version == "1"  # version 2 exists, but the alias points to 1
    assert info.run_id == registry["1"]
    assert info.uri == f"models:/{TEST_MODEL_NAME}/1"  # a concrete version, not the alias


def test_follows_alias_move(registry):
    from mlflow import MlflowClient

    MlflowClient().set_registered_model_alias(TEST_MODEL_NAME, "champion", "2")
    assert model_loader.resolve_model(SETTINGS).version == "2"


def test_model_info_endpoint(client, registry):
    r = client.get("/model-info")
    assert r.status_code == 200
    assert r.json() == {
        "name": TEST_MODEL_NAME,
        "alias": "champion",
        "version": "1",
        "run_id": registry["1"],
        "uri": f"models:/{TEST_MODEL_NAME}/1",
    }
    assert client.get("/ready").json() == {"status": "ready", "model_version": "1"}


def test_missing_alias_raises(registry):
    with pytest.raises(MlflowException):
        model_loader.resolve_model(Settings(model_name=TEST_MODEL_NAME, model_alias="nope"))


def test_missing_model_raises(mlflow_local):
    with pytest.raises(MlflowException):
        model_loader.resolve_model(Settings(model_name="does-not-exist"))


def test_model_uri_override(local_model_dir, mlflow_local):
    settings = Settings(model_name="does-not-exist", model_uri=str(local_model_dir))
    model, info = model_loader.load_model(settings)
    assert info.version == model_loader.LOCAL_VERSION
    assert info.name is None and info.run_id is None

    with TestClient(create_app(settings)) as client:
        wait_ready(client)
        assert client.get("/model-info").json()["version"] == "local"
        r = client.post("/predict", files={"file": ("a.jpg", image_bytes(), "image/jpeg")})
        assert r.status_code == 200
        assert r.json()["model_version"] == "local"


def test_make_test_model_script(tmp_path):
    # The folder CI mounts into the container must load through the same MODEL_URI path.
    from tests.fixtures.make_test_model import main

    out = tmp_path / "test-model"
    assert main([str(out)]) == 0
    assert main([str(out)]) == 0  # overwrites an existing folder
    _, info = model_loader.load_model(Settings(model_uri=str(out)))
    assert info.version == "local"


def test_rejects_model_with_wrong_output_size():
    from torch import nn

    wrong = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 1000))
    with pytest.raises(ValueError, match="expected"):
        model_loader.check_model(wrong)


def test_not_ready_until_loaded():
    """/ready is 503 while loading; the API refuses to predict; /health is fine all along."""
    release = threading.Event()

    def slow_loader(settings):
        release.wait(timeout=10)
        return tiny_model(), model_loader.ModelInfo("m", "champion", "7", "run", "models:/m/7")

    with TestClient(create_app(SETTINGS, loader=slow_loader)) as client:
        assert client.get("/health").status_code == 200
        r = client.get("/ready")
        assert r.status_code == 503
        assert r.json() == {"status": "loading"}
        assert client.get("/model-info").status_code == 503
        r = client.post("/predict", files={"file": ("a.jpg", image_bytes(), "image/jpeg")})
        assert r.status_code == 503

        release.set()
        wait_ready(client)
        assert client.get("/model-info").json()["version"] == "7"
        r = client.post("/predict", files={"file": ("a.jpg", image_bytes(), "image/jpeg")})
        assert r.json()["model_version"] == "7"


def test_loading_failure_stays_unready():
    def failing_loader(settings):
        raise MlflowException("registry unreachable")

    with TestClient(create_app(SETTINGS, loader=failing_loader)) as client:
        for _ in range(20):  # give the loader thread time to fail
            if client.get("/ready").json()["status"] == "error":
                break
            threading.Event().wait(0.05)
        r = client.get("/ready")
        assert r.status_code == 503
        assert r.json() == {"status": "error"}  # no internal details leak to the public
        assert client.get("/health").status_code == 200


def test_load_from_registry_end_to_end(registry):
    model, info = model_loader.load_model(SETTINGS)
    assert info.version == "1"
    assert not model.training


def test_cli_prints_resolved_champion(registry, monkeypatch, capsys):
    import json

    monkeypatch.setenv("MODEL_NAME", TEST_MODEL_NAME)
    monkeypatch.setenv("MODEL_ALIAS", "champion")
    monkeypatch.setenv("MODEL_URI", "")
    assert model_loader.main() == 0
    out = json.loads(capsys.readouterr().out)
    assert out["version"] == "1"
    assert out["run_id"] == registry["1"]


def test_health_reports_git_sha():
    def never_loads(settings):
        threading.Event().wait(10)

    app = create_app(Settings(git_sha="abc123"), loader=never_loads)
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok", "git_sha": "abc123"}


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("MODEL_NAME", "abc")
    monkeypatch.setenv("MODEL_ALIAS", "staging")
    monkeypatch.setenv("MODEL_URI", "")
    monkeypatch.setenv("MAX_UPLOAD_MB", "2.5")
    monkeypatch.setenv("LOG_LEVEL", "debug")
    monkeypatch.setenv("GIT_SHA", "deadbeef")
    s = Settings.from_env()
    assert s.git_sha == "deadbeef"
    assert (s.model_name, s.model_alias, s.model_uri) == ("abc", "staging", None)
    assert s.max_upload_bytes == int(2.5 * 1024 * 1024)
    assert s.log_level == "DEBUG"


def test_settings_defaults(monkeypatch):
    for var in ("MODEL_NAME", "MODEL_ALIAS", "MODEL_URI", "MAX_UPLOAD_MB", "LOG_LEVEL"):
        monkeypatch.delenv(var, raising=False)
    s = Settings.from_env()
    assert (s.model_name, s.model_alias, s.max_upload_mb) == ("waste-classifier", "champion", 5.0)


def test_git_sha_falls_back_to_build_file(monkeypatch, tmp_path):
    # Render starts prebuilt images without their ENV values, so the SHA must come from the file.
    from backend import settings as settings_module

    build_file = tmp_path / "BUILD_SHA"
    build_file.write_text("704e078\n")
    monkeypatch.setattr(settings_module, "BUILD_SHA_FILE", build_file)

    monkeypatch.delenv("GIT_SHA", raising=False)
    assert Settings.from_env().git_sha == "704e078"
    monkeypatch.setenv("GIT_SHA", "")  # present but empty: still use the file
    assert Settings.from_env().git_sha == "704e078"
    monkeypatch.setenv("GIT_SHA", "fromenv")  # the environment variable wins when set
    assert Settings.from_env().git_sha == "fromenv"


@pytest.mark.parametrize("content", [None, "", "unknown\n"], ids=["missing", "empty", "unknown"])
def test_git_sha_unknown_without_env_or_file(monkeypatch, tmp_path, content):
    from backend import settings as settings_module

    build_file = tmp_path / "BUILD_SHA"
    if content is not None:
        build_file.write_text(content)
    monkeypatch.setattr(settings_module, "BUILD_SHA_FILE", build_file)
    monkeypatch.delenv("GIT_SHA", raising=False)
    assert Settings.from_env().git_sha == "unknown"


def test_settings_rejects_bad_upload_limit(monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "0")
    with pytest.raises(ValueError):
        Settings.from_env()
