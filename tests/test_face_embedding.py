"""Face selection in FaceEmbeddingService and its effect on the face routes."""

from __future__ import annotations

import base64

import pytest

pytest.importorskip("insightface")

import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from zepiris.api.routes import build_api_router
from zepiris.config import Settings
from zepiris.deps import settings_dep
from zepiris.exception_handlers import register_exception_handlers
from zepiris.ml_inference.face_embedding import FaceEmbeddingService
from zepiris.ml_inference.routes import router as ml_router
from zepiris.schemas.ml_inference import (
    BlurDetectionResult,
    FaceEmbeddingResult,
    ImageQualityAssessmentResult,
    NSFWDetectionResult,
    SpoofDetectionResult,
)
from zepiris.services.embedding import FaceEmbeddingProvider

AREA_THRESHOLD = 0.01
IMAGE_SIDE = 400
TENANT = "site-a"

# 60x60 in 400x400 is 2.25% of the frame; 20x20 is 0.25%.
LARGE_BOX = (170.0, 170.0, 230.0, 230.0)
SMALL_BOX = (190.0, 190.0, 210.0, 210.0)


class _Detector:
    def __init__(self, boxes: list[tuple[float, float, float, float]]) -> None:
        self.boxes = boxes

    def detect(self, image, input_size=None, max_num=0, metric="default"):
        bboxes = np.array([[*box, 0.99] for box in self.boxes], dtype=np.float32).reshape(-1, 5)
        kpss = np.zeros((len(self.boxes), 5, 2), dtype=np.float32)
        return bboxes, kpss


class _Recognition:
    """Encodes the selected box so tests can tell which face was embedded."""

    def get(self, image, face):
        feature = np.zeros(512, dtype=np.float32)
        feature[:4] = face.bbox
        return feature


class _FaceApp:
    def __init__(self, boxes: list[tuple[float, float, float, float]]) -> None:
        self.det_model = _Detector(boxes)
        self.models = {"recognition": _Recognition()}


def _service(*boxes: tuple[float, float, float, float]) -> FaceEmbeddingService:
    service = FaceEmbeddingService(facial_area_threshold=AREA_THRESHOLD)
    service._face_app = _FaceApp(list(boxes))
    return service


def _image() -> np.ndarray:
    return np.full((IMAGE_SIDE, IMAGE_SIDE, 3), 128, dtype=np.uint8)


def _jpeg(image: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", image)
    assert ok
    return buf.tobytes()


def _embeds_box(result: FaceEmbeddingResult, box: tuple[float, float, float, float]) -> bool:
    embedded = np.asarray(result.embedding[:4])
    expected = np.asarray(box)
    return np.allclose(embedded / np.linalg.norm(embedded), expected / np.linalg.norm(expected))


def test_face_above_area_threshold_is_embedded() -> None:
    result = _service(LARGE_BOX).embed(_image())
    assert result.face_detected is True
    assert _embeds_box(result, LARGE_BOX)


def test_face_below_area_threshold_is_rejected() -> None:
    result = _service(SMALL_BOX).embed(_image())
    assert result.face_detected is False
    assert not any(result.embedding)


def test_all_faces_below_area_threshold_are_rejected() -> None:
    result = _service(SMALL_BOX, (10.0, 10.0, 30.0, 30.0)).embed(_image())
    assert result.face_detected is False


def test_area_counts_only_the_part_of_the_box_inside_the_frame() -> None:
    # 60x60 box, but only a 10x60 strip is inside the image (0.375% of the frame).
    result = _service((-50.0, 170.0, 10.0, 230.0)).embed(_image())
    assert result.face_detected is False


def test_qualifying_face_is_preferred_over_more_central_undersized_face() -> None:
    off_center = (20.0, 20.0, 80.0, 80.0)
    result = _service(SMALL_BOX, off_center).embed(_image())
    assert result.face_detected is True
    assert _embeds_box(result, off_center)


def test_embed_route_rejects_undersized_face() -> None:
    app = FastAPI()
    app.include_router(ml_router)
    app.state.face_embedding_service = _service(SMALL_BOX)
    payload = base64.b64encode(_jpeg(_image())).decode()

    response = TestClient(app).post("/v1/face/embed", json={"image_b64": payload})

    assert response.status_code == 200
    assert response.json()["face_detected"] is False


class _PassingIQA:
    def assess(self, image_bgr: np.ndarray, image_b64: str) -> ImageQualityAssessmentResult:
        return ImageQualityAssessmentResult(
            passed=True,
            nsfw=NSFWDetectionResult(is_safe=True, probability=0.01),
            spoof=SpoofDetectionResult(is_live=True, probability=0.95),
            blur=BlurDetectionResult(is_sharp=True, probability=0.95),
        )


class _LocalEmbedding(FaceEmbeddingProvider):
    def __init__(self, service: FaceEmbeddingService) -> None:
        self._service = service

    def embed(self, image_bgr: np.ndarray) -> FaceEmbeddingResult:
        return self._service.embed(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))


class _Images:
    def put_image(self, data: bytes, content_type: str = "application/octet-stream") -> str:
        return "faces/0001"


class _Match:
    def __init__(self, face_id: str, distance: float) -> None:
        self.face_id = face_id
        self.distance = distance


class _Index:
    def __init__(self) -> None:
        self.records: dict[str, list[float]] = {}

    def exists(self, face_id: str) -> bool:
        return face_id in self.records

    def insert(self, face_id: str, tenant: str, object_key: str, embedding: list[float]) -> None:
        self.records[face_id] = embedding

    def search(self, embedding, top_k, tenant=None, threshold=None) -> list[_Match]:
        return [_Match(face_id, 1.0) for face_id in self.records][:top_k]


@pytest.fixture
def face_api():
    service = _service(LARGE_BOX)

    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(build_api_router())
    app.dependency_overrides[settings_dep] = lambda: Settings(
        ml_inference_service_url="http://ml-test:8001"
    )
    app.state.minio_storage = _Images()
    app.state.iqa = _PassingIQA()
    app.state.embedding = _LocalEmbedding(service)
    app.state.milvus = _Index()
    return TestClient(app), service._face_app.det_model, app.state.milvus


def _upload() -> dict[str, tuple[str, bytes, str]]:
    return {"file": ("face.jpg", _jpeg(_image()), "image/jpeg")}


def test_insert_rejects_undersized_face(face_api) -> None:
    client, detector, index = face_api
    detector.boxes = [SMALL_BOX]

    response = client.post(
        "/v1/faces/insert", data={"id": "emp-1", "tenant": TENANT}, files=_upload()
    )

    assert response.status_code != 200
    assert "emp-1" not in index.records


def test_search_returns_no_match_for_undersized_face(face_api) -> None:
    client, detector, index = face_api
    enrolled = client.post(
        "/v1/faces/insert", data={"id": "emp-1", "tenant": TENANT}, files=_upload()
    )
    assert enrolled.status_code == 200
    assert "emp-1" in index.records

    detector.boxes = [SMALL_BOX]
    response = client.post(
        "/v1/faces/search", data={"id": "probe", "tenant": TENANT}, files=_upload()
    )

    assert response.status_code == 200
    body = response.json()
    assert body["imageQualityAssessment"]["passed"] is False
    assert body["searchResult"]["matches"] == []
