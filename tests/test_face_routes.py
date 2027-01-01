"""Face insert/upsert/search only store and enroll images that pass quality checks."""

import asyncio
from io import BytesIO

import cv2
import numpy as np
import pytest
from starlette.datastructures import UploadFile

from zepiris.api.routes.face import insert_face, search_face, upsert_face
from zepiris.exceptions import ImageQualityCheckFailedError
from zepiris.schemas.ml_inference import (
    BlurDetectionResult,
    ImageQualityAssessmentResult,
    NSFWDetectionResult,
    SpoofDetectionResult,
)
from zepiris.services.embedding import StubFaceEmbeddingService
from zepiris.services.minio_storage import MinioStorageService

EMBEDDING_DIM = 512


class _Settings:
    milvus_embedding_dim = EMBEDDING_DIM
    milvus_search_threshold = 0.5


class _FakeMinioClient:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def put_object(self, bucket_name, object_name, data, length, content_type=None) -> None:
        self.objects[object_name] = data.read()


class _FakeMilvus:
    def __init__(self) -> None:
        self.rows: dict[str, tuple[str, str]] = {}

    def exists(self, face_id: str) -> bool:
        return face_id in self.rows

    def insert(self, face_id: str, tenant: str, object_key: str, embedding) -> None:
        self.rows[face_id] = (tenant, object_key)

    def upsert(self, face_id: str, tenant: str, object_key: str, embedding) -> None:
        self.rows[face_id] = (tenant, object_key)

    def search(self, vector, top_k: int, tenant: str, threshold: float) -> list:
        return []


class _FixedIQA:
    def __init__(self, *, is_safe: bool) -> None:
        self._is_safe = is_safe

    def assess(self, image_bgr: np.ndarray, image_b64: str) -> ImageQualityAssessmentResult:
        return ImageQualityAssessmentResult(
            passed=self._is_safe,
            nsfw=NSFWDetectionResult(is_safe=self._is_safe, probability=0.8),
            spoof=SpoofDetectionResult(is_live=True, probability=0.9),
            blur=BlurDetectionResult(is_sharp=True, probability=0.95),
        )


def _sample_jpeg() -> bytes:
    image = np.zeros((48, 48, 3), dtype=np.uint8)
    image[:, :] = (70, 160, 30)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return encoded.tobytes()


def _call(route, raw: bytes, iqa: _FixedIQA, bucket: _FakeMinioClient, milvus: _FakeMilvus, **kw):
    return asyncio.run(
        route(
            _Settings(),
            MinioStorageService(bucket, "zepiris"),
            iqa,
            StubFaceEmbeddingService(EMBEDDING_DIM),
            milvus,
            id="face-1",
            tenant="tenant-a",
            file=UploadFile(file=BytesIO(raw), filename="face.jpg"),
            **kw,
        )
    )


@pytest.mark.parametrize("route", [insert_face, upsert_face])
def test_rejected_image_is_not_stored_or_enrolled(route) -> None:
    bucket, milvus = _FakeMinioClient(), _FakeMilvus()

    with pytest.raises(ImageQualityCheckFailedError) as exc_info:
        _call(route, _sample_jpeg(), _FixedIQA(is_safe=False), bucket, milvus)

    assert exc_info.value.detail["object_key"] is None
    assert bucket.objects == {}
    assert milvus.rows == {}


@pytest.mark.parametrize("route", [insert_face, upsert_face])
def test_undecodable_image_is_not_stored(route) -> None:
    bucket, milvus = _FakeMinioClient(), _FakeMilvus()

    with pytest.raises(ImageQualityCheckFailedError):
        _call(route, b"not an image", _FixedIQA(is_safe=True), bucket, milvus)

    assert bucket.objects == {}
    assert milvus.rows == {}


def test_search_with_rejected_image_does_not_store_it() -> None:
    bucket = _FakeMinioClient()

    result = _call(
        search_face,
        _sample_jpeg(),
        _FixedIQA(is_safe=False),
        bucket,
        _FakeMilvus(),
        top_k=5,
        threshold=None,
    )

    assert result.image_quality_assessment.passed is False
    assert result.search_result.matches == []
    assert bucket.objects == {}


@pytest.mark.parametrize("route", [insert_face, upsert_face])
def test_accepted_image_is_stored_and_enrolled(route) -> None:
    raw = _sample_jpeg()
    bucket, milvus = _FakeMinioClient(), _FakeMilvus()

    result = _call(route, raw, _FixedIQA(is_safe=True), bucket, milvus)

    assert result.user_operation_result.status == "success"
    tenant, object_key = milvus.rows["face-1"]
    assert tenant == "tenant-a"
    assert bucket.objects == {object_key: raw}
