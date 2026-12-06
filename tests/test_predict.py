"""POST /predict with valid images of different formats, modes and sizes."""

import logging

import pytest

from tests.conftest import image_bytes
from waste.labels import CLASS_TO_BIN, CLASSES


def post_image(client, data: bytes, filename="photo.jpg", content_type="image/jpeg"):
    return client.post("/predict", files={"file": (filename, data, content_type)})


def check_prediction(body: dict) -> None:
    assert set(body) == {"label", "confidence", "top3", "bin", "probabilities", "model_version"}
    probs = body["probabilities"]
    assert list(probs) == list(CLASSES)  # all 9 classes, in model output order
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-5)
    assert all(0.0 <= p <= 1.0 for p in probs.values())

    assert body["label"] in CLASSES
    assert body["bin"] == CLASS_TO_BIN[body["label"]]
    assert body["confidence"] == pytest.approx(max(probs.values()))

    top3 = body["top3"]
    assert len(top3) == 3
    assert top3[0]["label"] == body["label"]
    confidences = [t["confidence"] for t in top3]
    assert confidences == sorted(confidences, reverse=True)
    assert len({t["label"] for t in top3}) == 3


@pytest.mark.parametrize(
    ("mode", "fmt", "content_type"),
    [
        ("RGB", "JPEG", "image/jpeg"),
        ("RGB", "PNG", "image/png"),
        ("L", "JPEG", "image/jpeg"),  # grayscale
        ("L", "PNG", "image/png"),
        ("RGBA", "PNG", "image/png"),  # transparency
        ("P", "PNG", "image/png"),  # palette
        ("RGB", "WEBP", "image/webp"),
    ],
)
def test_formats_and_modes(client, mode, fmt, content_type):
    r = post_image(client, image_bytes(mode, fmt=fmt), f"photo.{fmt.lower()}", content_type)
    assert r.status_code == 200, r.text
    check_prediction(r.json())


@pytest.mark.parametrize("size", [(1, 1), (10, 500), (500, 10), (1200, 900)])
def test_unusual_sizes(client, size):
    r = post_image(client, image_bytes(size=size))
    assert r.status_code == 200, r.text
    check_prediction(r.json())


def test_reports_champion_version(client):
    r = post_image(client, image_bytes())
    assert r.json()["model_version"] == "1"


def test_deterministic(client):
    data = image_bytes(seed=7)
    assert post_image(client, data).json() == post_image(client, data).json()


def test_content_type_is_not_trusted(client):
    # The browser's content type can be wrong; the bytes decide whether it is an image.
    r = post_image(client, image_bytes(fmt="PNG"), "photo.jpg", "application/octet-stream")
    assert r.status_code == 200


def test_request_id_header(client):
    r = post_image(client, image_bytes())
    assert len(r.headers["X-Request-ID"]) == 32
    r = client.post(
        "/predict",
        files={"file": ("a.jpg", image_bytes(), "image/jpeg")},
        headers={"X-Request-ID": "abc-123"},
    )
    assert r.headers["X-Request-ID"] == "abc-123"


class ListHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


def test_one_log_line_per_prediction(client):
    handler = ListHandler()
    logging.getLogger("backend").addHandler(handler)
    try:
        r = post_image(client, image_bytes())
    finally:
        logging.getLogger("backend").removeHandler(handler)

    [record] = [rec for rec in handler.records if rec.getMessage() == "request"]
    assert record.request_id == r.headers["X-Request-ID"]
    assert record.status == 200
    assert record.path == "/predict"
    assert record.predicted == r.json()["label"]
    assert record.model_version == "1"
    assert record.latency_ms >= 0


def test_json_formatter():
    import json

    from backend.log import JsonFormatter

    record = logging.makeLogRecord({"msg": "request", "levelname": "INFO", "status": 200})
    line = json.loads(JsonFormatter().format(record))
    assert line["message"] == "request"
    assert line["status"] == 200
    assert "time" in line


def test_frontend_is_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert client.get("/app.js").status_code == 200
