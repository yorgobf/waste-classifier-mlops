"""Tests for waste.preprocessing: the shared image pipeline used by training and serving."""

import io

import pytest
import torch
from PIL import Image

from waste import preprocessing as pp


def image(mode, size=(300, 300), color=None):
    if color is None:
        color = {"L": 128, "RGBA": (10, 200, 30, 120), "P": 3}.get(mode, (10, 200, 30))
    return Image.new(mode, size, color)


def to_bytes(img, fmt="PNG"):
    buf = io.BytesIO()
    img.save(buf, fmt)
    return buf.getvalue()


@pytest.mark.parametrize(
    "img",
    [
        image("RGB"),
        image("L"),
        image("RGBA"),
        image("P"),
        image("RGB", size=(640, 300)),  # wide
        image("RGB", size=(200, 500)),  # tall
        image("RGB", size=(100, 100)),  # smaller than the crop
    ],
    ids=["rgb", "grayscale", "rgba", "palette", "wide", "tall", "small"],
)
@pytest.mark.parametrize("transform", [pp.eval_transforms, pp.train_transforms])
def test_output_shape(img, transform):
    out = transform()(pp.load_image(to_bytes(img)))
    assert out.shape == (3, pp.CROP, pp.CROP)
    assert out.dtype == torch.float32


def test_eval_transform_is_deterministic():
    img = Image.effect_noise((300, 260), 50).convert("RGB")
    t = pp.eval_transforms()
    assert torch.equal(t(img), t(img))


def test_normalization_is_applied():
    out = pp.eval_transforms()(image("RGB", color=(0, 0, 0)))
    # black pixels become (0 - mean) / std, which is negative
    expected = torch.tensor([-m / s for m, s in zip(pp.MEAN, pp.STD, strict=True)])
    assert torch.allclose(out[:, 0, 0], expected, atol=1e-5)
    assert out.min() < 0


def test_load_image_from_bytes_and_path(tmp_path):
    img = image("L")
    path = tmp_path / "gray.jpg"
    img.save(path)
    for source in (to_bytes(img, "JPEG"), path, str(path)):
        loaded = pp.load_image(source)
        assert loaded.mode == "RGB"
        assert loaded.size == img.size


def test_load_image_rgba_drops_alpha():
    assert pp.load_image(to_bytes(image("RGBA"))).mode == "RGB"


@pytest.mark.parametrize(
    "data", [b"", b"hello, this is text", b"\xff\xd8\xff\xe0 truncated jpeg"], ids=str
)
def test_load_image_rejects_non_images(data):
    with pytest.raises(pp.InvalidImageError, match="not a valid image"):
        pp.load_image(data)


def test_load_image_max_pixels():
    data = to_bytes(image("RGB", size=(200, 100)))
    assert pp.load_image(data, max_pixels=200 * 100).size == (200, 100)  # exactly at the limit
    with pytest.raises(pp.ImageTooLargeError, match="pixels"):
        pp.load_image(data, max_pixels=200 * 100 - 1)


def test_image_too_large_is_an_invalid_image():
    # Callers that only catch InvalidImageError still reject oversized images.
    assert issubclass(pp.ImageTooLargeError, pp.InvalidImageError)


def test_load_image_decompression_bomb(monkeypatch):
    # Pillow's own bomb check (2x MAX_IMAGE_PIXELS) becomes ImageTooLargeError, not a crash.
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)
    with pytest.raises(pp.ImageTooLargeError):
        pp.load_image(to_bytes(image("RGB", size=(100, 100))))


def test_load_image_missing_path(tmp_path):
    with pytest.raises((pp.InvalidImageError, FileNotFoundError)):
        pp.load_image(tmp_path / "missing.jpg")
