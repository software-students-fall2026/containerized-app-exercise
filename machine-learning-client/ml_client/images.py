"""Decoding uploaded image bytes into images the model can use."""

import io

from PIL import Image, ImageOps, UnidentifiedImageError


def load_image(data: bytes) -> Image.Image:
    """Decode image bytes into an upright RGB PIL image.

    Phone photos are often stored sideways with an EXIF orientation tag, so the
    tag is applied before detection. Raises ``ValueError`` for empty or
    non-image data.
    """
    if not data:
        raise ValueError("image data is empty")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("data is not a valid image") from exc
    return ImageOps.exif_transpose(image).convert("RGB")
