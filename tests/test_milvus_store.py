"""MilvusFaceStore connection behavior."""

import pytest

from zepiris.services import milvus_store
from zepiris.services.milvus_store import MilvusFaceStore


def test_connect_passes_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict] = []
    monkeypatch.setattr(milvus_store.connections, "connect", lambda **kw: calls.append(kw))
    store = MilvusFaceStore(
        alias="test",
        host="milvus",
        port=19530,
        collection_name="faces",
        embedding_dim=4,
        user="test-user",
        password="test-password",
    )
    store.connect()
    assert calls == [
        {
            "alias": "test",
            "host": "milvus",
            "port": "19530",
            "user": "test-user",
            "password": "test-password",
        }
    ]
