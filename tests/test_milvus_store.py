"""MilvusFaceStore filters against an in-memory collection (no Milvus server)."""

import ast

import pytest

from zepiris.services.milvus_store import MilvusFaceStore

VECTOR = [1.0, 0.0, 0.0, 0.0]

QUOTED_VALUES = [
    'nope" or face_id != "',
    'nope" || tenant != "',
    'nope\\" or face_id != \\"',
    'nope"\nor face_id != "',
]


class _Collection:
    """Evaluates the ``field == "literal"`` filters the store sends.

    Milvus and Python decode ``\\\\``, ``\\"``, ``\\n`` and ``\\r`` the same way, so a
    filter whose right-hand side is not one string literal fails to evaluate here.
    """

    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows

    def _matching(self, expr: str) -> list[dict]:
        field, literal = expr.split(" == ", 1)
        value = ast.literal_eval(literal)
        assert isinstance(value, str)
        return [row for row in self.rows if row[field] == value]

    def delete(self, expr: str) -> None:
        matched = self._matching(expr)
        self.rows = [row for row in self.rows if row not in matched]

    def flush(self) -> None:
        return None

    def query(self, expr: str, output_fields: list[str]) -> list[dict]:
        return [{f: row[f] for f in output_fields} for row in self._matching(expr)]

    def search(self, data, anns_field, param, limit, expr, output_fields) -> list[list[dict]]:
        rows = self._matching(expr) if expr else self.rows
        return [[{"distance": 1.0, **{f: row[f] for f in output_fields}} for row in rows[:limit]]]


def _store(*extra: tuple[str, str]) -> MilvusFaceStore:
    store = MilvusFaceStore(
        alias="test", host="127.0.0.1", port=19530, collection_name="faces", embedding_dim=4
    )
    rows = [("face-a", "tenant-a"), ("face-b", "tenant-b"), *extra]
    store._collection = _Collection(
        [{"face_id": f, "tenant": t, "object_key": f"objects/{f}"} for f, t in rows]
    )
    return store


def _face_ids(store: MilvusFaceStore) -> list[str]:
    return [row["face_id"] for row in store._collection.rows]


def test_delete_removes_only_the_given_face() -> None:
    store = _store()
    store.delete("face-a")
    assert _face_ids(store) == ["face-b"]


@pytest.mark.parametrize("face_id", QUOTED_VALUES)
def test_delete_treats_quotes_as_part_of_the_face_id(face_id: str) -> None:
    store = _store((face_id, "tenant-a"))
    store.delete(face_id)
    assert _face_ids(store) == ["face-a", "face-b"]


@pytest.mark.parametrize("face_id", QUOTED_VALUES)
def test_get_by_id_treats_quotes_as_part_of_the_face_id(face_id: str) -> None:
    store = _store()
    assert store.get_by_id(face_id) is None
    assert not store.exists(face_id)

    store = _store((face_id, "tenant-a"))
    assert store.get_by_id(face_id) == {
        "face_id": face_id,
        "tenant": "tenant-a",
        "object_key": f"objects/{face_id}",
    }


def test_search_filters_by_tenant() -> None:
    matches = _store().search(VECTOR, top_k=10, tenant="tenant-a")
    assert [m.face_id for m in matches] == ["face-a"]


@pytest.mark.parametrize("tenant", QUOTED_VALUES)
def test_search_treats_quotes_as_part_of_the_tenant(tenant: str) -> None:
    assert _store().search(VECTOR, top_k=10, tenant=tenant) == []

    matches = _store(("face-c", tenant)).search(VECTOR, top_k=10, tenant=tenant)
    assert [m.face_id for m in matches] == ["face-c"]
