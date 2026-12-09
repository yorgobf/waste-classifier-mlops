"""The smoke-test script, run against a real uvicorn server in a background thread.

CI, staging and deploy all rely on this script, so it must pass against a good server and fail
against a bad one.
"""

import io
import socket
import threading
import time

import pytest
import uvicorn
from PIL import Image

from backend.main import create_app
from backend.settings import Settings
from scripts import smoke_test
from tests.conftest import TEST_MODEL_NAME


def test_generated_png_is_a_valid_image():
    img = Image.open(io.BytesIO(smoke_test.make_png(64, 48)))
    img.load()
    assert img.size == (64, 48)
    assert img.mode == "RGB"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def serve(settings: Settings):
    """The real app, served over HTTP in a background thread; yields its base URL."""
    port = free_port()
    app = create_app(settings)
    config = uvicorn.Config(app, port=port, log_level="warning", access_log=False, ws="none")
    srv = uvicorn.Server(config)
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 15
    while not srv.started and time.monotonic() < deadline:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    srv.should_exit = True
    thread.join(timeout=10)


@pytest.fixture
def server(local_model_dir):
    """Served with the tiny local model (MODEL_URI): version "local", no registered name."""
    yield from serve(Settings(model_uri=str(local_model_dir), git_sha="abc123"))


@pytest.fixture
def registry_server(registry):
    """Served from the local registry: waste-classifier-test@champion = version 1."""
    yield from serve(Settings(model_name=TEST_MODEL_NAME))


def test_passes_against_good_server(server, capsys):
    assert smoke_test.main([server, "--expect-version", "local", "--timeout", "30"]) == 0
    assert "all checks passed" in capsys.readouterr().out


def test_waits_for_expected_model_version(server):
    # After a retrain, Render restarts the SAME image with a new champion: the smoke test must
    # keep waiting while the old model is served, and fail if the new one never shows up.
    with pytest.raises(SystemExit, match="waiting for model version 3"):
        smoke_test.main([server, "--expect-version", "3", "--timeout", "2"])


def test_passes_with_expected_model_name(registry_server, capsys):
    args = [registry_server, "--expect-model", TEST_MODEL_NAME, "--expect-version", "1"]
    assert smoke_test.main([*args, "--timeout", "30"]) == 0
    assert f"serves model {TEST_MODEL_NAME}" in capsys.readouterr().out


def test_same_version_of_another_model_is_not_enough(registry_server):
    # Switching production to a new registered name: the old instance serves version 1 of the OLD
    # name, the new champion is version 1 of the NEW name. The version alone would pass.
    args = [registry_server, "--expect-model", "waste-classifier", "--expect-version", "1"]
    with pytest.raises(SystemExit, match=f"serving model {TEST_MODEL_NAME}"):
        smoke_test.main([*args, "--timeout", "2"])


def test_fails_when_nothing_is_listening():
    with pytest.raises(SystemExit, match="not ready within"):
        smoke_test.main([f"http://127.0.0.1:{free_port()}", "--timeout", "1"])


def test_passes_when_new_commit_is_serving(server, capsys):
    assert smoke_test.main([server, "--expect-sha", "abc123", "--timeout", "30"]) == 0
    assert "serves commit abc123" in capsys.readouterr().out


def test_waits_for_new_commit(server):
    # The old instance (commit abc123) is up and ready, but the deploy expects def456: the smoke
    # test must keep waiting instead of passing against the old version.
    with pytest.raises(SystemExit, match="waiting for def456"):
        smoke_test.main([server, "--expect-sha", "def456", "--timeout", "2"])
