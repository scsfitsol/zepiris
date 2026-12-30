"""ML inference service: request body size limit (no model weights needed)."""

from __future__ import annotations

import base64
import sys
import types
from contextlib import asynccontextmanager

import anyio
import cv2
import numpy as np
import pytest

from zepiris.schemas.ml_inference import FaceEmbeddingResult

INFERENCE_ROUTES = (
    "/v1/iqa/nsfw_check",
    "/v1/iqa/spoof_check",
    "/v1/iqa/blur_check",
    "/v1/face/embed",
    "/v1/iqa/assess",
)
CHUNK_BYTES = 64 * 1024


def _install_ml_import_stubs() -> None:
    """Let ``zepiris.ml_inference`` import without the optional ``ml`` extras.

    Only names used at import time are provided; real libraries are never replaced.
    """
    try:
        import torch  # noqa: F401
    except ModuleNotFoundError:
        torch, nn = types.ModuleType("torch"), types.ModuleType("torch.nn")
        nn.Module = type("Module", (), {})
        torch.nn = nn
        tv = types.ModuleType("torchvision")
        tv.models = types.ModuleType("torchvision.models")
        tv.transforms = types.ModuleType("torchvision.transforms")
        for module in (torch, nn, tv, tv.models, tv.transforms):
            sys.modules.setdefault(module.__name__, module)
    try:
        import insightface  # noqa: F401
    except ModuleNotFoundError:
        insightface = types.ModuleType("insightface")
        insightface.app = types.ModuleType("insightface.app")
        insightface.app.common = types.ModuleType("insightface.app.common")
        insightface.app.FaceAnalysis = type("FaceAnalysis", (), {})
        insightface.app.common.Face = type("Face", (), {})
        for module in (insightface, insightface.app, insightface.app.common):
            sys.modules.setdefault(module.__name__, module)


class _RecordingService:
    """Stands in for the face embedding service and records the decoded image."""

    def __init__(self) -> None:
        self.shapes: list[tuple[int, ...]] = []

    def embed(self, image_rgb: np.ndarray) -> FaceEmbeddingResult:
        self.shapes.append(image_rgb.shape)
        return FaceEmbeddingResult(face_detected=False, embedding=[], embedding_dim=0)


@pytest.fixture
def service() -> _RecordingService:
    return _RecordingService()


@pytest.fixture
def make_app(service: _RecordingService):
    _install_ml_import_stubs()
    from zepiris.ml_inference.app import create_app, get_ml_settings

    def factory():
        get_ml_settings.cache_clear()
        app = create_app()

        @asynccontextmanager
        async def lifespan(application):
            for name in (
                "nsfw_service",
                "spoof_service",
                "blur_service",
                "face_embedding_service",
                "iqa_service",
            ):
                setattr(application.state, name, service)
            yield

        app.router.lifespan_context = lifespan
        return app

    yield factory
    get_ml_settings.cache_clear()


async def _call(app, method: str, path: str, body: bytes, content_length: bool):
    """Drive the ASGI app in 64 KiB body chunks; return (status, body bytes it read)."""
    chunks = [body[i : i + CHUNK_BYTES] for i in range(0, len(body), CHUNK_BYTES)] or [b""]
    sent = 0
    pulled = 0
    status = None

    async def receive():
        nonlocal sent, pulled
        if sent < len(chunks):
            chunk = chunks[sent]
            sent += 1
            pulled += len(chunk)
            return {"type": "http.request", "body": chunk, "more_body": sent < len(chunks)}
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal status
        if message["type"] == "http.response.start":
            status = message["status"]

    headers = [(b"content-type", b"application/json")]
    if content_length:
        headers.append((b"content-length", str(len(body)).encode()))
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 40000),
        "server": ("ml-inference", 8001),
        "root_path": "",
    }
    await app(scope, receive, send)
    return status, pulled


def _post(app, path: str, body: bytes, *, content_length: bool) -> tuple[int, int, int]:
    async def run():
        async with app.router.lifespan_context(app):
            status, pulled = await _call(app, "POST", path, body, content_length)
            health, _ = await _call(app, "GET", "/healthz", b"", False)
        return status, pulled, health

    return anyio.run(run)


def _image_json(image_b64: bytes) -> bytes:
    return b'{"image_b64":"' + image_b64 + b'"}'


@pytest.mark.parametrize("path", INFERENCE_ROUTES)
@pytest.mark.parametrize("content_length", [True, False])
def test_oversized_body_is_rejected_before_buffering(make_app, service, path, content_length):
    from zepiris.ml_inference.app import DEFAULT_MAX_REQUEST_BODY_BYTES

    body = _image_json(b"A" * (DEFAULT_MAX_REQUEST_BODY_BYTES * 2))

    status, pulled, health = _post(make_app(), path, body, content_length=content_length)

    assert status == 413
    assert pulled <= (0 if content_length else DEFAULT_MAX_REQUEST_BODY_BYTES + CHUNK_BYTES)
    assert health == 200
    assert service.shapes == []


def test_default_limit_fits_reencoded_max_upload() -> None:
    _install_ml_import_stubs()
    from zepiris.ml_inference.app import DEFAULT_MAX_REQUEST_BODY_BYTES
    from zepiris.schemas.face import MAX_IMAGE_SIZE_BYTES

    max_upload_json = len(_image_json(b"A" * (4 * -(-MAX_IMAGE_SIZE_BYTES // 3))))
    assert max_upload_json < DEFAULT_MAX_REQUEST_BODY_BYTES < 2 * max_upload_json


@pytest.mark.parametrize("content_length", [True, False])
def test_image_within_limit_reaches_model(make_app, service, content_length):
    ok, jpeg = cv2.imencode(".jpg", np.zeros((32, 48, 3), dtype=np.uint8))
    assert ok
    body = _image_json(base64.b64encode(jpeg.tobytes()))

    status, pulled, _ = _post(make_app(), "/v1/face/embed", body, content_length=content_length)

    assert status == 200
    assert pulled == len(body)
    assert service.shapes == [(32, 48, 3)]


def test_limit_is_configurable(make_app, monkeypatch):
    monkeypatch.setenv("ML_SERVICE_MAX_REQUEST_BODY_BYTES", "1024")
    app = make_app()

    status, _, _ = _post(app, "/v1/iqa/blur_check", _image_json(b"A" * 1024), content_length=False)
    assert status == 413

    status, _, _ = _post(app, "/v1/iqa/blur_check", _image_json(b"A" * 512), content_length=False)
    assert status == 400
