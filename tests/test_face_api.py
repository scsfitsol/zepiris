"""Face routes: bearer-credential authentication and per-tenant record scoping.

Routes run without the app lifespan (no MinIO/Milvus/ML service). ``FakeCollection``
stands in for ``pymilvus.Collection`` so ``MilvusFaceStore`` still builds the real
filter expressions; like Milvus, an empty filter matches every row.
"""

from __future__ import annotations

import re
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pymilvus import CollectionSchema, DataType, FieldSchema

from zepiris.api.routes import build_api_router
from zepiris.config import get_settings
from zepiris.exception_handlers import register_exception_handlers
from zepiris.schemas.ml_inference import (
    BlurDetectionResult,
    ImageQualityAssessmentResult,
    NSFWDetectionResult,
    SpoofDetectionResult,
)
from zepiris.services.embedding import StubFaceEmbeddingService
from zepiris.services.milvus_store import MilvusFaceStore
from zepiris.services.minio_storage import MinioStorageService

ACME = "acme"
GLOBEX = "globex"
TOKENS = {ACME: "placeholder-token-acme", GLOBEX: "placeholder-token-globex"}
FACE_ID = "employee-100"
EMBEDDING_DIM = 8

_EQUALS = re.compile(r'^\s*(\w+)\s*==\s*"((?:[^"\\]|\\.)*)"\s*$')


class FakeCollection:
    """In-memory collection for the single-field equality filters the store issues."""

    def __init__(self, name: str, schema: Any = None, using: str = "default") -> None:
        self.schema = schema
        self.rows: list[dict[str, Any]] = []
        self._names = [field.name for field in schema.fields]
        self._primary = next(field.name for field in schema.fields if field.is_primary)

    def has_index(self) -> bool:
        return True

    def load(self) -> None:
        return None

    def flush(self) -> None:
        return None

    def _to_rows(self, data: list[list[Any]]) -> list[dict[str, Any]]:
        return [dict(zip(self._names, values, strict=True)) for values in zip(*data, strict=True)]

    def _matching(self, expr: str | None) -> list[dict[str, Any]]:
        if not expr or not expr.strip():
            return list(self.rows)
        match = _EQUALS.match(expr)
        if match is None:
            raise ValueError(f"unsupported filter {expr!r}")
        field, literal = match.group(1), re.sub(r"\\(.)", r"\1", match.group(2))
        return [row for row in self.rows if row[field] == literal]

    def insert(self, data: list[list[Any]]) -> None:
        self.rows.extend(self._to_rows(data))

    def upsert(self, data: list[list[Any]]) -> None:
        for row in self._to_rows(data):
            self.rows = [old for old in self.rows if old[self._primary] != row[self._primary]]
            self.rows.append(row)

    def delete(self, expr: str) -> None:
        doomed = self._matching(expr)
        self.rows = [row for row in self.rows if row not in doomed]

    def query(self, expr: str, output_fields: list[str]) -> list[dict[str, Any]]:
        return [{field: row[field] for field in output_fields} for row in self._matching(expr)]

    def search(
        self,
        data: list[list[float]],
        anns_field: str,
        param: dict[str, Any],
        limit: int,
        expr: str | None,
        output_fields: list[str],
    ) -> list[list[dict[str, Any]]]:
        query = np.asarray(data[0])
        hits = []
        for row in self._matching(expr):
            vector = np.asarray(row["embedding"])
            score = float(query @ vector / (np.linalg.norm(query) * np.linalg.norm(vector)))
            hits.append({"distance": score, **{field: row[field] for field in output_fields}})
        hits.sort(key=lambda hit: hit["distance"], reverse=True)
        return [hits[:limit]]


class FakeMinio:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def put_object(self, bucket: str, key: str, data: Any, length: int, **_: Any) -> None:
        self.objects[key] = data.read(length)


class PassingIQA:
    def assess(self, image_bgr: np.ndarray, image_b64: str) -> ImageQualityAssessmentResult:
        return ImageQualityAssessmentResult(
            passed=True,
            nsfw=NSFWDetectionResult(is_safe=True, probability=1.0),
            spoof=SpoofDetectionResult(is_live=True, probability=1.0),
            blur=BlurDetectionResult(is_sharp=True, probability=1.0),
        )


@pytest.fixture
def face_store(monkeypatch: pytest.MonkeyPatch) -> MilvusFaceStore:
    monkeypatch.setattr(
        "zepiris.services.milvus_store.utility.has_collection", lambda *a, **k: False
    )
    monkeypatch.setattr("zepiris.services.milvus_store.Collection", FakeCollection)
    return MilvusFaceStore("test", "localhost", 19530, "faces", EMBEDDING_DIM)


@pytest.fixture
def minio() -> FakeMinio:
    return FakeMinio()


@pytest.fixture
def client(
    monkeypatch: pytest.MonkeyPatch, face_store: MilvusFaceStore, minio: FakeMinio
) -> TestClient:
    monkeypatch.setenv("ZEPIRIS_ML_INFERENCE_SERVICE_URL", "http://ml.test")
    monkeypatch.setenv("ZEPIRIS_MILVUS_EMBEDDING_DIM", str(EMBEDDING_DIM))
    monkeypatch.setenv(
        "ZEPIRIS_FACE_API_CREDENTIALS",
        ",".join(f"{tenant}={token}" for tenant, token in TOKENS.items()),
    )
    get_settings.cache_clear()
    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(build_api_router())
    app.state.minio_storage = MinioStorageService(minio, "zepiris")
    app.state.iqa = PassingIQA()
    app.state.embedding = StubFaceEmbeddingService(EMBEDDING_DIM)
    app.state.milvus = face_store
    yield TestClient(app)
    get_settings.cache_clear()


def _auth(tenant: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {TOKENS[tenant]}"}


def _jpeg(seed: int) -> bytes:
    image = np.random.default_rng(seed).integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return encoded.tobytes()


def _post(
    client: TestClient,
    op: str,
    image: bytes,
    *,
    headers: dict[str, str],
    face_id: str = FACE_ID,
    tenant: str | None = None,
) -> Any:
    data = {"id": face_id} if tenant is None else {"id": face_id, "tenant": tenant}
    return client.post(
        f"/v1/faces/{op}",
        data=data,
        files={"file": ("face.jpg", image, "image/jpeg")},
        headers=headers,
    )


def _matches(client: TestClient, tenant: str, image: bytes) -> list[str]:
    response = _post(client, "search", image, headers=_auth(tenant), face_id="query")
    assert response.status_code == 200
    return [match["id"] for match in response.json()["searchResult"]["matches"]]


def _enroll(client: TestClient, tenant: str, image: bytes, face_id: str = FACE_ID) -> None:
    response = _post(client, "insert", image, headers=_auth(tenant), face_id=face_id)
    assert response.status_code == 200


def test_tenant_can_enroll_and_search_its_own_faces(client: TestClient) -> None:
    image = _jpeg(1)
    response = _post(client, "insert", image, headers=_auth(ACME), tenant=ACME)
    assert response.status_code == 200
    assert _matches(client, ACME, image) == [FACE_ID]
    record = client.get(f"/v1/faces/get/{FACE_ID}", headers=_auth(ACME))
    assert record.status_code == 200
    assert record.json()["tenant"] == ACME


@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": "Bearer not-a-configured-token"}, {"Authorization": "Basic YTpi"}],
    ids=["missing", "unknown-token", "wrong-scheme"],
)
def test_face_routes_reject_unauthenticated_callers(
    client: TestClient, minio: FakeMinio, headers: dict[str, str]
) -> None:
    image = _jpeg(2)
    _enroll(client, ACME, image)
    stored = dict(minio.objects)

    for op in ("insert", "upsert", "search"):
        assert _post(client, op, image, headers=headers, tenant=ACME).status_code == 401
    assert client.get(f"/v1/faces/get/{FACE_ID}", headers=headers).status_code == 401
    delete = client.delete("/v1/faces/delete", params={"id": FACE_ID}, headers=headers)
    assert delete.status_code == 401

    assert minio.objects == stored
    assert _matches(client, ACME, image) == [FACE_ID]


def test_form_tenant_cannot_select_another_tenant(client: TestClient, minio: FakeMinio) -> None:
    acme_image, globex_image = _jpeg(3), _jpeg(4)
    _enroll(client, ACME, acme_image)
    stored = dict(minio.objects)

    for op in ("insert", "upsert", "search"):
        response = _post(client, op, globex_image, headers=_auth(GLOBEX), tenant=ACME)
        assert response.status_code == 403

    assert minio.objects == stored
    assert _matches(client, ACME, acme_image) == [FACE_ID]
    assert _matches(client, ACME, globex_image) == []


def test_other_tenant_cannot_read_or_delete_record(client: TestClient) -> None:
    image = _jpeg(5)
    _enroll(client, ACME, image)

    assert client.get(f"/v1/faces/get/{FACE_ID}", headers=_auth(GLOBEX)).status_code == 404
    delete = client.delete("/v1/faces/delete", params={"id": FACE_ID}, headers=_auth(GLOBEX))
    assert delete.status_code == 200
    assert delete.json()["userOperationResult"]["status"] == "not_found"
    assert _matches(client, ACME, image) == [FACE_ID]


def test_blank_form_tenant_searches_only_caller_tenant(client: TestClient) -> None:
    image = _jpeg(6)
    _enroll(client, ACME, image)

    response = _post(client, "search", image, headers=_auth(GLOBEX), face_id="query", tenant="")
    assert response.status_code == 200
    assert response.json()["searchResult"]["matches"] == []


def test_face_id_is_unique_only_inside_a_tenant(client: TestClient) -> None:
    acme_image, globex_image = _jpeg(7), _jpeg(8)
    _enroll(client, ACME, acme_image)
    _enroll(client, GLOBEX, globex_image)
    assert _matches(client, ACME, acme_image) == [FACE_ID]
    assert _matches(client, ACME, globex_image) == []

    upsert = _post(client, "upsert", acme_image, headers=_auth(GLOBEX))
    assert upsert.status_code == 200
    assert _matches(client, ACME, acme_image) == [FACE_ID]
    assert client.get(f"/v1/faces/get/{FACE_ID}", headers=_auth(ACME)).json()["tenant"] == ACME

    delete = client.delete("/v1/faces/delete", params={"id": FACE_ID}, headers=_auth(ACME))
    assert delete.json()["userOperationResult"]["status"] == "success"
    assert _matches(client, ACME, acme_image) == []
    assert _matches(client, GLOBEX, acme_image) == [FACE_ID]

    duplicate = _post(client, "insert", globex_image, headers=_auth(GLOBEX))
    assert duplicate.status_code == 409


@pytest.mark.parametrize("face_id", ['x" || tenant != "', 'x" or face_id != "'])
def test_face_id_cannot_widen_record_filter(client: TestClient, face_id: str) -> None:
    image = _jpeg(9)
    _enroll(client, ACME, image)

    assert client.get(f"/v1/faces/get/{face_id}", headers=_auth(GLOBEX)).status_code == 404
    delete = client.delete("/v1/faces/delete", params={"id": face_id}, headers=_auth(GLOBEX))
    assert delete.json()["userOperationResult"]["status"] == "not_found"
    assert _matches(client, ACME, image) == [FACE_ID]


@pytest.mark.parametrize("tenant", ["", "  ", None])
def test_store_operations_require_tenant(face_store: MilvusFaceStore, tenant: Any) -> None:
    vector = [1.0] + [0.0] * (EMBEDDING_DIM - 1)
    face_store.insert(FACE_ID, ACME, "faces/acme", vector)

    with pytest.raises(ValueError):
        face_store.search(vector, top_k=5, tenant=tenant)
    with pytest.raises(ValueError):
        face_store.get_by_id(FACE_ID, tenant)
    with pytest.raises(ValueError):
        face_store.delete(FACE_ID, tenant)
    with pytest.raises(ValueError):
        face_store.insert(FACE_ID, tenant, "faces/other", vector)

    assert [m.face_id for m in face_store.search(vector, top_k=5, tenant=ACME)] == [FACE_ID]


def test_store_search_excludes_other_tenants(face_store: MilvusFaceStore) -> None:
    vector = [1.0] + [0.0] * (EMBEDDING_DIM - 1)
    face_store.insert("acme-person", ACME, "faces/acme", vector)
    face_store.insert("globex-person", GLOBEX, "faces/globex", vector)

    found = face_store.search(vector, top_k=5, tenant=ACME, threshold=0.5)
    assert [(m.face_id, m.tenant) for m in found] == [("acme-person", ACME)]


def test_store_rejects_collection_keyed_by_face_id(monkeypatch: pytest.MonkeyPatch) -> None:
    legacy = CollectionSchema(
        [
            FieldSchema("face_id", DataType.VARCHAR, max_length=128, is_primary=True),
            FieldSchema("embedding", DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM),
        ]
    )
    monkeypatch.setattr(
        "zepiris.services.milvus_store.utility.has_collection", lambda *a, **k: True
    )
    monkeypatch.setattr(
        "zepiris.services.milvus_store.Collection",
        lambda name, using: FakeCollection(name, schema=legacy),
    )
    store = MilvusFaceStore("test", "localhost", 19530, "faces", EMBEDDING_DIM)
    with pytest.raises(RuntimeError, match="record_key"):
        store.ensure_collection()
