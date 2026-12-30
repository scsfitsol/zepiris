from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    connections,
    utility,
)

RECORD_KEY_FIELD = "record_key"


def _require_tenant(tenant: str) -> str:
    if not isinstance(tenant, str) or not tenant.strip():
        raise ValueError("tenant is required")
    return tenant


def _record_key(face_id: str, tenant: str) -> str:
    """Primary key for one face id inside one tenant."""
    payload = json.dumps([_require_tenant(tenant), face_id], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _string_literal(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


@dataclass
class VectorMatch:
    face_id: str
    tenant: str
    object_key: str
    distance: float


class MilvusFaceStore:
    """Milvus 2.x collection keyed by (tenant, face_id); every operation is tenant-scoped."""

    def __init__(
        self,
        alias: str,
        host: str,
        port: int,
        collection_name: str,
        embedding_dim: int,
    ) -> None:
        self._alias = alias
        self._host = host
        self._port = port
        self._collection_name = collection_name
        self._embedding_dim = embedding_dim
        self._collection: Collection | None = None

    def connect(self) -> None:
        connections.connect(alias=self._alias, host=self._host, port=str(self._port))

    def disconnect(self) -> None:
        connections.disconnect(alias=self._alias)
        self._collection = None

    def ensure_collection(self) -> Collection:
        if self._collection is not None:
            return self._collection

        fields = [
            FieldSchema(
                name=RECORD_KEY_FIELD,
                dtype=DataType.VARCHAR,
                max_length=64,
                is_primary=True,
            ),
            FieldSchema(
                name="face_id",
                dtype=DataType.VARCHAR,
                max_length=128,
            ),
            FieldSchema(
                name="tenant",
                dtype=DataType.VARCHAR,
                max_length=256,
            ),
            FieldSchema(
                name="object_key",
                dtype=DataType.VARCHAR,
                max_length=512,
            ),
            FieldSchema(
                name="embedding",
                dtype=DataType.FLOAT_VECTOR,
                dim=self._embedding_dim,
            ),
        ]
        schema = CollectionSchema(fields, description="ZepIris face embeddings")

        if utility.has_collection(self._collection_name, using=self._alias):
            col = Collection(self._collection_name, using=self._alias)
            primary = col.schema.primary_field
            if primary is None or primary.name != RECORD_KEY_FIELD:
                raise RuntimeError(
                    f"Milvus collection {self._collection_name!r} is not keyed by "
                    f"{RECORD_KEY_FIELD!r}; migrate it or set ZEPIRIS_MILVUS_COLLECTION "
                    "to a new collection"
                )
        else:
            col = Collection(
                name=self._collection_name,
                schema=schema,
                using=self._alias,
            )

        if not col.has_index():
            col.create_index(
                field_name="embedding",
                index_params={
                    "index_type": "FLAT",
                    "metric_type": "COSINE",
                    "params": {},
                },
            )
        col.load()
        self._collection = col
        return col

    def insert(self, face_id: str, tenant: str, object_key: str, embedding: list[float]) -> None:
        col = self.ensure_collection()
        key = _record_key(face_id, tenant)
        col.insert([[key], [face_id], [tenant], [object_key], [embedding]])
        col.flush()

    def search(
        self,
        embedding: list[float],
        top_k: int,
        tenant: str,
        threshold: float | None = None,
    ) -> list[VectorMatch]:
        expr = f"tenant == {_string_literal(_require_tenant(tenant))}"
        col = self.ensure_collection()
        if top_k < 1:
            return []

        results = col.search(
            data=[embedding],
            anns_field="embedding",
            param={"metric_type": "COSINE", "params": {}},
            limit=top_k,
            expr=expr,
            output_fields=["face_id", "tenant", "object_key"],
        )
        matches: list[VectorMatch] = []
        for hit in results[0]:
            distance = float(hit.get("distance", 0.0))
            if threshold is not None and distance < threshold:
                continue
            if hit.get("tenant") != tenant:
                continue
            matches.append(
                VectorMatch(
                    face_id=str(hit.get("face_id") or ""),
                    tenant=str(hit.get("tenant") or ""),
                    object_key=str(hit.get("object_key") or ""),
                    distance=distance,
                )
            )
        return matches

    def delete(self, face_id: str, tenant: str) -> None:
        """Delete one tenant's face record by ID."""
        expr = f"{RECORD_KEY_FIELD} == {_string_literal(_record_key(face_id, tenant))}"
        col = self.ensure_collection()
        col.delete(expr)
        col.flush()

    def upsert(self, face_id: str, tenant: str, object_key: str, embedding: list[float]) -> None:
        """Atomically insert or replace one tenant's face record."""
        col = self.ensure_collection()
        key = _record_key(face_id, tenant)
        col.upsert([[key], [face_id], [tenant], [object_key], [embedding]])
        col.flush()

    def get_by_id(self, face_id: str, tenant: str) -> dict | None:
        """Retrieve one tenant's face record by ID."""
        expr = f"{RECORD_KEY_FIELD} == {_string_literal(_record_key(face_id, tenant))}"
        col = self.ensure_collection()
        results = col.query(expr=expr, output_fields=["face_id", "tenant", "object_key"])
        for result in results:
            if result.get("tenant") == tenant and result.get("face_id") == face_id:
                return {
                    "face_id": str(result.get("face_id") or ""),
                    "tenant": str(result.get("tenant") or ""),
                    "object_key": str(result.get("object_key") or ""),
                }
        return None

    def exists(self, face_id: str, tenant: str) -> bool:
        """Check if a face ID exists inside a tenant."""
        return self.get_by_id(face_id, tenant) is not None
