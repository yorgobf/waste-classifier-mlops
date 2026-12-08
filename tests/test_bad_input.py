"""POST /predict with inputs that must be rejected with a clear 4xx, never a 500."""

import io

import pytest
from PIL import Image

from tests.conftest import image_bytes


def post(client, data: bytes, filename="photo.jpg", content_type="image/jpeg"):
    return client.post("/predict", files={"file": (filename, data, content_type)})


def assert_client_error(r, status: int, words: str) -> None:
    assert r.status_code == status, r.text
    assert words in r.json()["detail"]


def test_text_file(client):
    r = post(client, b"hello, not an image", "notes.txt", "text/plain")
    assert_client_error(r, 415, "image")


def test_text_file_disguised_as_jpeg(client):
    assert_client_error(post(client, b"hello, not an image", "photo.jpg"), 415, "image")


def test_empty_file(client):
    assert_client_error(post(client, b""), 400, "empty")


def test_truncated_jpeg(client):
    data = image_bytes(size=(200, 200))
    assert_client_error(post(client, data[: len(data) // 3]), 415, "image")


def test_corrupt_jpeg_header(client):
    data = bytearray(image_bytes())
    data[2:40] = b"\x00" * 38  # keep the JPEG magic bytes, destroy the header after them
    assert_client_error(post(client, bytes(data)), 415, "image")


def test_pdf(client):
    r = post(client, b"%PDF-1.4\n%...\n", "doc.pdf", "application/pdf")
    assert_client_error(r, 415, "image")


def test_oversized_file(client):
    # The client fixture allows 1 MB. Random bytes with a JPEG start: the size is checked first.
    data = b"\xff\xd8\xff" + b"\x00" * (2 * 1024 * 1024)
    assert_client_error(post(client, data), 413, "larger than 1 MB")


def test_file_just_over_limit(client):
    # Just above 1 MB passes the Content-Length pre-check (which leaves room for the multipart
    # envelope), so this exercises the check on the bytes actually read.
    data = b"\xff\xd8\xff" + b"\x00" * (1024 * 1024)
    assert_client_error(post(client, data), 413, "larger than 1 MB")


def test_too_many_pixels(client, monkeypatch):
    # A huge but highly compressible image: small upload, enormous when decoded.
    from backend import main

    monkeypatch.setattr(main, "MAX_IMAGE_PIXELS", 100 * 100)
    buf = io.BytesIO()
    Image.new("RGB", (200, 200)).save(buf, format="PNG")
    assert_client_error(post(client, buf.getvalue(), "big.png", "image/png"), 413, "pixels")


def test_missing_file_field(client):
    assert client.post("/predict").status_code == 422
    assert client.post("/predict", data={"other": "x"}).status_code == 422


def test_wrong_method(client):
    # GET falls through to the static frontend mounted at "/" (404); other methods get a 405.
    assert client.get("/predict").status_code == 404
    assert client.put("/predict").status_code == 405


@pytest.mark.parametrize(
    ("data", "status"),
    [(b"", 400), (b"garbage", 415), (b"\x00" * (2 * 1024 * 1024), 413)],
    ids=["empty", "garbage", "oversized"],  # never the raw bytes: test ids go into an env var
)
def test_errors_carry_request_id(client, data, status):
    r = post(client, data)
    assert r.status_code == status
    assert r.headers["X-Request-ID"]


def test_app_keeps_working_after_bad_input(client):
    post(client, b"garbage")
    assert post(client, image_bytes()).status_code == 200
