# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Non-provisioning clients and explicit dense/strict library policies."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from qdrant_client import models

from memflow import MemFlow, QdrantStore
from tests.fakes import FakeSkillStore


@pytest.mark.parametrize("exists", [False, True])
def test_non_provisioning_store_never_creates_collections_or_indexes(exists):
    client = MagicMock()
    client.collection_exists.return_value = exists
    client.get_collection.return_value = SimpleNamespace(
        config=SimpleNamespace(
            params=SimpleNamespace(
                vectors={"dense": models.VectorParams(size=3, distance="Cosine")},
                sparse_vectors={"sparse": models.SparseVectorParams()},
            )
        )
    )
    with patch("qdrant_client.QdrantClient", return_value=client):
        store = QdrantStore(emb_api_base="http://embedding", emb_dim=3, provision=False)
    assert store._named_schema is exists
    assert store.supports_hybrid is exists
    client.create_collection.assert_not_called()
    client.create_payload_index.assert_not_called()
    client.upsert.assert_not_called()


def test_explicit_dense_policy_ignores_inherited_hybrid_tuning(monkeypatch, caplog):
    monkeypatch.setenv("MEMFLOW_HYBRID_SEARCH_ENABLED", "on")
    monkeypatch.setenv("MEMFLOW_HYBRID_RRF_K", "sensitive-invalid-value")
    manager = MemFlow(store=FakeSkillStore(), use_env=False, hybrid_search=False)
    assert manager.search_skills("example") == []
    assert not caplog.text


@pytest.mark.parametrize("text", ["short", "long sentence. " * 50])
def test_explicit_strict_embedding_never_falls_back(monkeypatch, text):
    monkeypatch.setenv("MEMFLOW_EMBEDDING_STRICT", "off")
    monkeypatch.setenv("MEMFLOW_HYBRID_SEARCH_ENABLED", "on")
    with patch.object(QdrantStore, "_init_collection"):
        store = QdrantStore(
            emb_api_base="http://embedding",
            emb_dim=3,
            emb_max_tokens=20,
            strict_embedding=True,
            create_with_sparse=False,
        )
    assert not store._create_with_sparse
    with patch.object(store, "_embed_chunk", side_effect=RuntimeError("unavailable")):
        with pytest.raises(RuntimeError, match="unavailable"):
            store._compute_emb(text)
