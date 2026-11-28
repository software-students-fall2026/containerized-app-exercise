"""Helpers shared by the ML client tests."""

import io

from PIL import Image


def make_image_bytes(size=(64, 48), fmt="JPEG", exif=None) -> bytes:
    """Return encoded bytes of a solid-color test image."""
    buffer = io.BytesIO()
    image = Image.new("RGB", size, color=(200, 50, 50))
    if exif is not None:
        image.save(buffer, fmt, exif=exif)
    else:
        image.save(buffer, fmt)
    return buffer.getvalue()
