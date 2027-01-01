"""Face search similarity cutoff, with fake ML services and an in-memory collection."""

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pymilvus.client.search_result import Hit

from zepiris.api.routes import build_api_router
from zepiris.config import Settings
from zepiris.deps import embedding_dep, iqa_dep, milvus_dep, minio_dep, settings_dep
from zepiris.schemas.ml_inference import (
    BlurDetectionResult,
    FaceEmbeddingResult,
    ImageQualityAssessmentResult,
    NSFWDetectionResult,
    SpoofDetectionResult,
)
from zepiris.services.milvus_store import MilvusFaceStore

TENANT = "warehouse"
SERVER_CUTOFF = 0.5
STRONG_FACE_ID = "employee-strong"
WEAK_FACE_ID = "employee-weak"
# COSINE similarity of the probe to each enrolled face; larger is closer.
SCORES = {STRONG_FACE_ID: 0.95, WEAK_FACE_ID: 0.3}


class _PassingIQA:
    def assess(self, image_bgr: np.ndarray, image_b64: str) -> ImageQualityAssessmentResult:
        return ImageQualityAssessmentResult(
            passed=True,
            nsfw=NSFWDetectionResult(is_safe=True, probability=1.0),
            spoof=SpoofDetectionResult(is_live=True, probability=1.0),
            blur=BlurDetectionResult(is_sharp=True, probability=1.0),
        )


class _FixedEmbedding:
    def __init__(self, dim: int) -> None:
        self._dim = dim

    def embed(self, image_bgr: np.ndarray) -> FaceEmbeddingResult:
        return FaceEmbeddingResult(
            face_detected=True, embedding=[0.1] * self._dim, embedding_dim=self._dim
        )


class _MemoryMinio:
    def put_image(self, data: bytes, content_type: str = "application/octet-stream") -> str:
        return "faces/probe"


class _ScoredCollection:
    """Returns every enrolled face with its fixed score, like a search with no radius."""

    def search(self, data, anns_field, param, limit, expr=None, output_fields=None, **kwargs):
        ranked = sorted(SCORES.items(), key=lambda item: item[1], reverse=True)[:limit]
        entity = {"tenant": TENANT, "object_key": "faces/enrolled"}
        return [
            [
                Hit(
                    {
                        "face_id": face_id,
                        "distance": score,
                        "entity": {"face_id": face_id, **entity},
                    },
                    pk_name="face_id",
                )
                for face_id, score in ranked
            ]
        ]


class _FakeStore(MilvusFaceStore):
    def ensure_collection(self) -> _ScoredCollection:
        return _ScoredCollection()


def _store(settings: Settings, min_similarity: float | None = None) -> _FakeStore:
    return _FakeStore(
        alias="face-search-test",
        host=settings.milvus_host,
        port=settings.milvus_port,
        collection_name=settings.milvus_collection,
        embedding_dim=settings.milvus_embedding_dim,
        min_similarity=min_similarity,
    )


@pytest.fixture
def settings() -> Settings:
    return Settings(
        ml_inference_service_url="http://ml.test", milvus_search_threshold=SERVER_CUTOFF
    )


@pytest.fixture
def client(settings: Settings) -> TestClient:
    app = FastAPI()
    app.include_router(build_api_router())
    app.dependency_overrides[settings_dep] = lambda: settings
    app.dependency_overrides[minio_dep] = _MemoryMinio
    app.dependency_overrides[iqa_dep] = _PassingIQA
    app.dependency_overrides[embedding_dep] = lambda: _FixedEmbedding(settings.milvus_embedding_dim)
    app.dependency_overrides[milvus_dep] = lambda: _store(settings)
    return TestClient(app)


def _search_ids(client: TestClient, threshold: str | None = None) -> set[str]:
    ok, encoded = cv2.imencode(".jpg", np.full((32, 32, 3), 128, dtype=np.uint8))
    assert ok
    response = client.post(
        "/v1/faces/search",
        data={"id": "check-in", "tenant": TENANT},
        files={"file": ("selfie.jpg", encoded.tobytes(), "image/jpeg")},
        params={} if threshold is None else {"threshold": threshold},
    )
    assert response.status_code == 200, response.text
    return {match["id"] for match in response.json()["searchResult"]["matches"]}


def test_search_uses_server_cutoff_by_default(client: TestClient) -> None:
    assert _search_ids(client) == {STRONG_FACE_ID}


@pytest.mark.parametrize("threshold", ["-1", "0", "0.29", "0.4999", "-inf", "nan"])
def test_search_ignores_threshold_below_server_cutoff(client: TestClient, threshold: str) -> None:
    assert _search_ids(client, threshold) == {STRONG_FACE_ID}


def test_search_threshold_above_server_cutoff_tightens_results(client: TestClient) -> None:
    assert _search_ids(client, "0.99") == set()


@pytest.mark.parametrize("threshold", [None, -1.0, 0.0, float("nan")])
def test_store_min_similarity_is_a_floor(settings: Settings, threshold: float | None) -> None:
    store = _store(settings, min_similarity=SERVER_CUTOFF)
    matches = store.search([0.1] * settings.milvus_embedding_dim, top_k=5, threshold=threshold)
    assert [m.face_id for m in matches] == [STRONG_FACE_ID]


def test_store_threshold_can_raise_min_similarity(settings: Settings) -> None:
    store = _store(settings, min_similarity=SERVER_CUTOFF)
    assert store.search([0.1] * settings.milvus_embedding_dim, top_k=5, threshold=0.99) == []
