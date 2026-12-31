"""Decoded image size limits on face uploads and ML inference image payloads."""

from __future__ import annotations

import base64
import struct
import subprocess
import sys
import zlib
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from zepiris.api.routes.face import _decode_upload
from zepiris.api.routes.face import router as face_router
from zepiris.config import Settings
from zepiris.deps import embedding_dep, iqa_dep, milvus_dep, minio_dep, settings_dep
from zepiris.exception_handlers import register_exception_handlers
from zepiris.image_limits import (
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_SIDE,
    ImageDimensionsError,
    check_dimensions,
)
from zepiris.schemas.face import MAX_IMAGE_SIZE_BYTES

FACE_ROUTES = ("search", "insert", "upsert")
INFERENCE_PATHS = (
    "/v1/iqa/nsfw_check",
    "/v1/iqa/spoof_check",
    "/v1/iqa/blur_check",
    "/v1/face/embed",
    "/v1/iqa/assess",
)


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def solid_rgb_png(width: int, height: int) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    compressor = zlib.compressobj(9)
    row = b"\x00" * (1 + width * 3)
    idat = b"".join(compressor.compress(row) for _ in range(height)) + compressor.flush()
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def jpeg_declaring(width: int, height: int) -> bytes:
    """8x8 baseline JPEG whose start-of-frame header declares ``width`` x ``height``."""
    ok, encoded = cv2.imencode(".jpg", np.zeros((8, 8, 3), dtype=np.uint8))
    assert ok
    data = bytearray(encoded.tobytes())
    sof = data.index(b"\xff\xc0")
    data[sof + 5 : sof + 7] = height.to_bytes(2, "big")
    data[sof + 7 : sof + 9] = width.to_bytes(2, "big")
    return bytes(data)


@pytest.fixture(scope="module", params=("png_8192_square", "jpeg_8192_square", "png_long_side"))
def oversized_image(request: pytest.FixtureRequest) -> bytes:
    raw = {
        "png_8192_square": lambda: solid_rgb_png(8192, 8192),
        "jpeg_8192_square": lambda: jpeg_declaring(8192, 8192),
        "png_long_side": lambda: solid_rgb_png(MAX_IMAGE_SIDE + 1, 1),
    }[request.param]()
    assert len(raw) <= MAX_IMAGE_SIZE_BYTES
    return raw


def test_check_dimensions_bounds() -> None:
    check_dimensions(MAX_IMAGE_SIDE, MAX_IMAGE_PIXELS // MAX_IMAGE_SIDE)
    for width, height in (
        (MAX_IMAGE_SIDE + 1, 1),
        (1, MAX_IMAGE_SIDE + 1),
        (4097, 4096),
    ):
        with pytest.raises(ImageDimensionsError):
            check_dimensions(width, height)


def test_ordinary_face_image_still_decodes() -> None:
    decoded = _decode_upload(solid_rgb_png(32, 32))
    assert decoded is not None
    assert decoded.shape == (32, 32, 3)


@pytest.mark.parametrize("width,height", [(MAX_IMAGE_SIDE + 1, 1), (4097, 4096)])
def test_importing_zepiris_caps_opencv_decode(width: int, height: int) -> None:
    """OpenCV reads its limits when ``cv2`` is imported, so ``zepiris`` must set them first."""
    script = (
        "import sys, zepiris, cv2, numpy as np\n"
        "data = np.frombuffer(sys.stdin.buffer.read(), np.uint8)\n"
        "try:\n"
        "    cv2.imdecode(data, cv2.IMREAD_COLOR)\n"
        "except cv2.error:\n"
        "    sys.exit(0)\n"
        "sys.exit(1)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        input=solid_rgb_png(width, height),
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr.decode()[-2000:]


@pytest.fixture
def face_api() -> tuple[TestClient, MagicMock, MagicMock]:
    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(face_router, prefix="/v1/faces")
    minio = MagicMock()
    ml = MagicMock()
    app.dependency_overrides[settings_dep] = lambda: Settings(
        ml_inference_service_url="http://ml-test:8001"
    )
    app.dependency_overrides[minio_dep] = lambda: minio
    app.dependency_overrides[iqa_dep] = lambda: ml
    app.dependency_overrides[embedding_dep] = lambda: ml
    app.dependency_overrides[milvus_dep] = lambda: ml
    return TestClient(app), minio, ml


@pytest.mark.parametrize("route", FACE_ROUTES)
def test_face_routes_reject_oversized_image_before_storing(
    route: str,
    oversized_image: bytes,
    face_api: tuple[TestClient, MagicMock, MagicMock],
) -> None:
    client, minio, ml = face_api
    response = client.post(
        f"/v1/faces/{route}",
        data={"id": "face-1", "tenant": "tenant-1"},
        files={"file": ("face.bin", oversized_image, "application/octet-stream")},
    )
    assert response.status_code == 422, response.text
    assert "image_dimensions_too_large" in response.json()["detail"]
    minio.put_image.assert_not_called()
    assert ml.method_calls == []


@pytest.fixture
def inference_api() -> tuple[TestClient, MagicMock]:
    pytest.importorskip("torch")
    pytest.importorskip("insightface")
    from zepiris.ml_inference import deps
    from zepiris.ml_inference.routes import router

    app = FastAPI()
    app.include_router(router)
    model = MagicMock()
    for dependency in (deps._nsfw, deps._spoof, deps._blur, deps._face_embedding, deps._iqa):
        app.dependency_overrides[dependency] = lambda: model
    return TestClient(app), model


@pytest.mark.parametrize("path", INFERENCE_PATHS)
def test_inference_routes_reject_oversized_image(
    path: str,
    oversized_image: bytes,
    inference_api: tuple[TestClient, MagicMock],
) -> None:
    client, model = inference_api
    response = client.post(path, json={"image_b64": base64.b64encode(oversized_image).decode()})
    assert response.status_code == 422, response.text
    assert "image_dimensions_too_large" in response.json()["detail"]
    assert model.method_calls == []


def test_ordinary_inference_image_still_decodes() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("insightface")
    from zepiris.ml_inference.routes import _decode_base64_image

    raw = solid_rgb_png(32, 32)
    assert _decode_base64_image(base64.b64encode(raw).decode()).shape == (32, 32, 3)
