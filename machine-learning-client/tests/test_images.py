"""Tests for decoding uploaded images."""

import io

import pytest
from PIL import Image

from ml_client.images import load_image
from tests.helpers import make_image_bytes

EXIF_ORIENTATION_TAG = 0x0112
ROTATED_90_CW = 6


@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
def test_load_image_decodes_common_formats(fmt):
    """JPEG and PNG uploads decode to RGB images of the right size."""
    image = load_image(make_image_bytes(size=(64, 48), fmt=fmt))
    assert image.size == (64, 48)
    assert image.mode == "RGB"


def test_load_image_converts_to_rgb():
    """Images with transparency are converted to RGB."""
    data = make_image_bytes(fmt="PNG")
    rgba = Image.open(io.BytesIO(data)).convert("RGBA")
    buffer = io.BytesIO()
    rgba.save(buffer, "PNG")
    assert load_image(buffer.getvalue()).mode == "RGB"


def test_load_image_applies_exif_rotation():
    """A sideways phone photo is rotated upright using its EXIF tag."""
    exif = Image.Exif()
    exif[EXIF_ORIENTATION_TAG] = ROTATED_90_CW
    data = make_image_bytes(size=(64, 48), exif=exif)
    assert load_image(data).size == (48, 64)


def test_load_image_rejects_empty_data():
    """Empty uploads raise ValueError."""
    with pytest.raises(ValueError, match="empty"):
        load_image(b"")


def test_load_image_rejects_non_image_data():
    """Bytes that are not an image raise ValueError."""
    with pytest.raises(ValueError, match="not a valid image"):
        load_image(b"definitely not an image")


def test_load_image_rejects_truncated_image():
    """A partially uploaded image raises ValueError."""
    data = make_image_bytes(size=(200, 200))
    with pytest.raises(ValueError, match="not a valid image"):
        load_image(data[: len(data) // 2])
