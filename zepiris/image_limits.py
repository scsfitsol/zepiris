"""Decoded-size limits for images accepted by the face API and the ML inference service.

Upload byte caps only bound the compressed payload; a small PNG or JPEG can declare a bitmap
of a billion pixels. These limits bound the decoded bitmap instead and are enforced both from
the image header (before decoding) and by OpenCV itself.

This module must not import ``cv2``: :func:`apply_opencv_limits` runs from
``zepiris/__init__.py`` because OpenCV reads its limits only once, when ``cv2`` is imported.
"""

from __future__ import annotations

import io
import os

from PIL import Image

MAX_IMAGE_SIDE = 8192
MAX_IMAGE_PIXELS = 4096 * 4096


class ImageDimensionsError(ValueError):
    """Image declares or decodes to dimensions beyond the decode limits."""

    def __init__(self) -> None:
        super().__init__(
            f"image_dimensions_too_large_max_{MAX_IMAGE_SIDE}px_side_{MAX_IMAGE_PIXELS}_pixels"
        )


def apply_opencv_limits() -> None:
    os.environ["OPENCV_IO_MAX_IMAGE_WIDTH"] = str(MAX_IMAGE_SIDE)
    os.environ["OPENCV_IO_MAX_IMAGE_HEIGHT"] = str(MAX_IMAGE_SIDE)
    os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(MAX_IMAGE_PIXELS)


def check_dimensions(width: int, height: int) -> None:
    if width > MAX_IMAGE_SIDE or height > MAX_IMAGE_SIDE or width * height > MAX_IMAGE_PIXELS:
        raise ImageDimensionsError()


def check_encoded_dimensions(raw: bytes) -> None:
    """Reject ``raw`` if its header declares dimensions beyond the limits, without decoding.

    Formats Pillow cannot parse are left to OpenCV, which enforces the same limits once
    :func:`apply_opencv_limits` has run.
    """
    try:
        with Image.open(io.BytesIO(raw)) as image:
            width, height = image.size
    except Image.DecompressionBombError:
        raise ImageDimensionsError() from None
    except Exception:
        return
    check_dimensions(width, height)
