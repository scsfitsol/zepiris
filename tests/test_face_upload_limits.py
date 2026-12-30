"""Face routes: upload size limits and which requests keep an image in object storage.

Uploads over the size limit are rejected while the body streams in, and only a
successful insert or upsert leaves an image in storage.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from minio.helpers import read_part_data
from starlette.datastructures import UploadFile

from zepiris.api.routes import build_api_router
from zepiris.config import get_settings
from zepiris.deps import embedding_dep, iqa_dep, milvus_dep, minio_dep, settings_dep
from zepiris.exception_handlers import register_exception_handlers
from zepiris.schemas.face import MAX_IMAGE_SIZE_BYTES
from zepiris.schemas.ml_inference import (
    BlurDetectionResult,
    FaceEmbeddingResult,
    ImageQualityAssessmentResult,
    NSFWDetectionResult,
    SpoofDetectionResult,
)
from zepiris.services.minio_storage import MinioStorageService

_OVERSIZED_BYTES = MAX_IMAGE_SIZE_BYTES * 3
_ROUTES = ("/v1/faces/search", "/v1/faces/insert", "/v1/faces/upsert")


class RecordingObjectClient:
    """In-memory stand-in for the MinIO client methods the storage service uses."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def put_object(
        self,
        bucket_name: str,
        object_name: str,
        data,
        length: int,
        content_type: str = "application/octet-stream",
        **_ignored: object,
    ) -> SimpleNamespace:
        blob = read_part_data(data, length)
        if len(blob) != length:
            raise OSError(f"stream shorter than length: expected {length}, got {len(blob)}")
        self.objects[object_name] = blob
        return SimpleNamespace(bucket_name=bucket_name, object_name=object_name)

    def remove_object(
        self,
        bucket_name: str,
        object_name: str,
        version_id: str | None = None,
    ) -> None:
        del bucket_name, version_id
        self.objects.pop(object_name, None)


class QualityGate:
    def __init__(self, passed: bool) -> None:
        self.passed = passed
        self.calls = 0

    def assess(self, image_bgr: np.ndarray, image_b64: str) -> ImageQualityAssessmentResult:
        del image_bgr, image_b64
        self.calls += 1
        return ImageQualityAssessmentResult(
            passed=self.passed,
            nsfw=NSFWDetectionResult(is_safe=True, probability=1.0),
            spoof=SpoofDetectionResult(is_live=True, probability=1.0),
            blur=BlurDetectionResult(is_sharp=self.passed, probability=1.0 if self.passed else 0.0),
        )


class EmbeddingGate:
    def __init__(self, dim: int) -> None:
        self._dim = dim

    def embed(self, image_bgr: np.ndarray) -> FaceEmbeddingResult:
        del image_bgr
        vector = [0.0] * self._dim
        return FaceEmbeddingResult(
            face_detected=True,
            embedding=vector,
            embedding_dim=self._dim,
        )


class VectorStore:
    def __init__(self) -> None:
        self.object_keys: dict[str, str] = {}
        self.fail_insert = False
        self.fail_upsert = False

    def search(self, vector, top_k: int, tenant: str, threshold: float):
        del vector, top_k, tenant, threshold
        return []

    def exists(self, face_id: str) -> bool:
        return face_id in self.object_keys

    def insert(self, face_id: str, tenant: str, object_key: str, embedding: list[float]) -> None:
        del tenant, embedding
        if self.fail_insert:
            raise RuntimeError("vector store unavailable")
        self.object_keys[face_id] = object_key

    def upsert(
        self, face_id: str, tenant: str, object_key: str, embedding: list[float]
    ) -> str | None:
        del tenant, embedding
        if self.fail_upsert:
            raise RuntimeError("vector store unavailable")
        previous = self.object_keys.get(face_id)
        self.object_keys[face_id] = object_key
        return previous


@pytest.fixture
def upload_reads(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record how many upload bytes the handler pulls into memory."""
    sizes: list[int] = []
    original = UploadFile.read

    async def wrapped(self: UploadFile, size: int = -1) -> bytes:
        data = await original(self, size)
        sizes.append(len(data))
        return data

    monkeypatch.setattr(UploadFile, "read", wrapped)
    return sizes


@pytest.fixture
def face_api(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ZEPIRIS_ML_INFERENCE_SERVICE_URL", "http://127.0.0.1:9")
    get_settings.cache_clear()
    settings = get_settings()
    client = RecordingObjectClient()
    quality = QualityGate(passed=True)
    vectors = VectorStore()
    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(build_api_router())
    app.dependency_overrides[settings_dep] = lambda: settings
    app.dependency_overrides[minio_dep] = lambda: MinioStorageService(client, "faces")
    app.dependency_overrides[iqa_dep] = lambda: quality
    app.dependency_overrides[embedding_dep] = lambda: EmbeddingGate(settings.milvus_embedding_dim)
    app.dependency_overrides[milvus_dep] = lambda: vectors
    yield SimpleNamespace(
        app=app, store=client, quality=quality, vectors=vectors, settings=settings
    )
    get_settings.cache_clear()


def _jpeg() -> bytes:
    image = np.full((48, 48, 3), (30, 90, 200), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return encoded.tobytes()


def _post(client: TestClient, path: str, payload: bytes) -> object:
    return client.post(
        path,
        data={"id": "face-1", "tenant": "tenant-1"},
        files={"file": ("face.bin", payload, "application/octet-stream")},
    )


def _assert_handled(response) -> None:
    """The face route ran. Request-validation errors use a list ``detail``."""
    body = response.json()
    detail = body.get("detail")
    assert not isinstance(detail, list)


def _multipart(payload_size: int) -> tuple[bytes, list[bytes]]:
    boundary = b"----zepirisboundary"
    head = (
        b"--" + boundary + b"\r\n"
        b'Content-Disposition: form-data; name="id"\r\n\r\n'
        b"face-1\r\n"
        b"--" + boundary + b"\r\n"
        b'Content-Disposition: form-data; name="tenant"\r\n\r\n'
        b"tenant-1\r\n"
        b"--" + boundary + b"\r\n"
        b'Content-Disposition: form-data; name="file"; filename="face.bin"\r\n'
        b"Content-Type: application/octet-stream\r\n\r\n"
    )
    tail = b"\r\n--" + boundary + b"--\r\n"
    block = b"B" * (256 * 1024)
    chunks = [head]
    remaining = payload_size
    while remaining:
        take = block if remaining >= len(block) else block[:remaining]
        chunks.append(take)
        remaining -= len(take)
    chunks.append(tail)
    return boundary, chunks


def _invoke(
    app: FastAPI, path: str, chunks: list[bytes], headers: list[tuple[bytes, bytes]]
) -> int:
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 50000),
        "server": ("test", 80),
    }
    index = 0

    async def receive() -> dict:
        nonlocal index
        if index >= len(chunks):
            return {"type": "http.request", "body": b"", "more_body": False}
        body = chunks[index]
        index += 1
        return {"type": "http.request", "body": body, "more_body": index < len(chunks)}

    status = 0

    async def send(message: dict) -> None:
        nonlocal status
        if message["type"] == "http.response.start":
            status = int(message["status"])

    async def run() -> None:
        await app(scope, receive, send)

    asyncio.run(run())
    return status


@pytest.mark.parametrize("path", _ROUTES)
def test_oversized_upload_is_rejected_without_buffering_or_storing(
    face_api,
    upload_reads: list[int],
    path: str,
) -> None:
    payload = b"A" * _OVERSIZED_BYTES
    with TestClient(face_api.app) as client:
        response = _post(client, path, payload)

    _assert_handled(response)
    assert response.status_code == 413
    assert sum(upload_reads) < _OVERSIZED_BYTES
    assert face_api.store.objects == {}


@pytest.mark.parametrize("path", _ROUTES)
def test_image_just_over_limit_is_rejected(face_api, path: str) -> None:
    with TestClient(face_api.app) as client:
        response = _post(client, path, b"A" * (MAX_IMAGE_SIZE_BYTES + 1))

    assert response.status_code == 422
    assert response.json()["detail"].startswith("image_too_large_")
    assert face_api.store.objects == {}


def test_oversized_body_is_rejected_when_content_length_understates_it(
    face_api,
    upload_reads: list[int],
) -> None:
    boundary, chunks = _multipart(_OVERSIZED_BYTES)
    status = _invoke(
        face_api.app,
        "/v1/faces/insert",
        chunks,
        [
            (b"content-type", b"multipart/form-data; boundary=" + boundary),
            (b"content-length", b"10"),
        ],
    )
    assert status == 413
    assert sum(upload_reads) < _OVERSIZED_BYTES
    assert face_api.store.objects == {}


def test_oversized_chunked_body_is_rejected_without_buffering(
    face_api,
    upload_reads: list[int],
) -> None:
    boundary, chunks = _multipart(_OVERSIZED_BYTES)
    status = _invoke(
        face_api.app,
        "/v1/faces/upsert",
        chunks,
        [(b"content-type", b"multipart/form-data; boundary=" + boundary)],
    )
    assert status == 413
    assert sum(upload_reads) < _OVERSIZED_BYTES
    assert face_api.store.objects == {}


@pytest.mark.parametrize("path", _ROUTES)
def test_undecodable_upload_is_not_retained(face_api, path: str) -> None:
    payload = b"not-an-image"
    with TestClient(face_api.app) as client:
        response = _post(client, path, payload)

    _assert_handled(response)
    assert response.status_code < 500
    assert face_api.store.objects == {}


@pytest.mark.parametrize("path", _ROUTES)
def test_failed_quality_check_does_not_retain_image(face_api, path: str) -> None:
    face_api.quality.passed = False
    with TestClient(face_api.app) as client:
        response = _post(client, path, _jpeg())

    _assert_handled(response)
    assert face_api.quality.calls == 1
    assert face_api.store.objects == {}


def test_insert_does_not_retain_image_when_face_already_exists(face_api) -> None:
    face_api.vectors.object_keys["face-1"] = "faces/existing"
    with TestClient(face_api.app) as client:
        response = _post(client, "/v1/faces/insert", _jpeg())

    _assert_handled(response)
    assert response.status_code >= 400
    assert face_api.store.objects == {}


@pytest.mark.parametrize(
    ("path", "flag"),
    [("/v1/faces/insert", "fail_insert"), ("/v1/faces/upsert", "fail_upsert")],
)
def test_enrollment_failure_does_not_retain_image(face_api, path: str, flag: str) -> None:
    setattr(face_api.vectors, flag, True)
    with TestClient(face_api.app) as client:
        response = _post(client, path, _jpeg())

    _assert_handled(response)
    assert response.status_code >= 400
    assert face_api.store.objects == {}


@pytest.mark.parametrize("path", ("/v1/faces/insert", "/v1/faces/upsert"))
def test_successful_enrollment_retains_image(face_api, path: str) -> None:
    with TestClient(face_api.app) as client:
        response = _post(client, path, _jpeg())

    _assert_handled(response)
    assert response.status_code == 200
    assert len(face_api.store.objects) == 1


def test_upsert_replaces_previous_image(face_api) -> None:
    with TestClient(face_api.app) as client:
        for _ in range(3):
            assert _post(client, "/v1/faces/upsert", _jpeg()).status_code == 200

    assert list(face_api.store.objects) == [face_api.vectors.object_keys["face-1"]]
