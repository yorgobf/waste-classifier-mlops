"""Image preprocessing shared by training and serving.

This is the ONLY place where images are loaded, resized and normalized. ``ml/`` (training,
evaluation) and ``backend/`` (serving) both import from here. If the two sides prepared images
differently, the live model would silently perform worse (training/serving skew).

- ``eval_transforms()``: deterministic; used for validation, evaluation AND serving.
- ``train_transforms()``: random augmentation for training only, ending in the same normalization.
"""

from __future__ import annotations

import io
from os import PathLike

from PIL import Image, UnidentifiedImageError
from torchvision import transforms

RESIZE = 256
CROP = 224
# ImageNet statistics: the pretrained MobileNetV3 backbone expects inputs normalized with them.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class InvalidImageError(ValueError):
    """Raised when input bytes or a file are not a decodable image."""


class ImageTooLargeError(InvalidImageError):
    """Raised when an image has more pixels than allowed (protects memory when serving)."""


def eval_transforms() -> transforms.Compose:
    """Resize(256) -> CenterCrop(224) -> ToTensor -> Normalize. Deterministic."""
    return transforms.Compose(
        [
            transforms.Resize(RESIZE),
            transforms.CenterCrop(CROP),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )


def train_transforms() -> transforms.Compose:
    """Random crop, flip and light color jitter, then the same ToTensor + Normalize as eval."""
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(CROP, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )


def load_image(data: bytes | str | PathLike, max_pixels: int | None = None) -> Image.Image:
    """Open an image from raw bytes or a file path and return it as RGB.

    Grayscale, RGBA (transparency dropped), palette and CMYK images all become 3-channel RGB.
    Raises InvalidImageError if the input cannot be decoded as an image, and ImageTooLargeError if
    it has more than max_pixels pixels (checked from the header, before the pixels are decoded).
    """
    source = io.BytesIO(data) if isinstance(data, bytes | bytearray) else data
    try:
        with Image.open(source) as img:
            if max_pixels is not None and img.width * img.height > max_pixels:
                raise ImageTooLargeError(
                    f"image is {img.width}x{img.height} pixels; the limit is {max_pixels:,} pixels"
                )
            return img.convert("RGB")  # convert() forces a full decode and returns a copy
    except Image.DecompressionBombError as exc:
        raise ImageTooLargeError(str(exc)) from exc
    except ImageTooLargeError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise InvalidImageError(f"not a valid image: {exc}") from exc
