# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import socket
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import httpx
import pytest

from memflow import plugin_sparse as sparse


@pytest.fixture
def resource(tmp_path, monkeypatch):
    # Use real FastEmbed inference with a tiny, known English stopword file.
    body = b"the\nand\n"
    path = tmp_path / "resources" / "english.txt"
    monkeypatch.setattr(sparse, "resource_dir", lambda: path.parent)
    monkeypatch.setattr(sparse, "STOPWORDS_SHA256", hashlib.sha256(body).hexdigest())
    response = httpx.Response(
        200, content=body, request=httpx.Request("GET", "https://example.org")
    )
    download = Mock(return_value=response)
    monkeypatch.setattr(sparse.httpx, "get", download)
    return path, download


def test_concurrent_preparation_and_offline_load(resource, monkeypatch):
    path, download = resource
    monkeypatch.setenv("UV_SYSTEM_CERTS", "true")
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda _: sparse.prepare_model(), range(2)))
    assert download.call_count == 1
    assert isinstance(download.call_args.kwargs["verify"], sparse.ssl.SSLContext)
    download.side_effect = AssertionError("unexpected acquisition")
    sparse._load.cache_clear()
    monkeypatch.setattr(
        socket.socket, "connect", Mock(side_effect=AssertionError("network"))
    )
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(path.parent / "ambient"))
    monkeypatch.setenv("QDRANT_SPARSE_MODEL", "other")
    sparse.prepare_model()
    model = sparse.get_model()
    assert len(next(model.query_embed("the")).indices) == 0
    assert len(next(model.query_embed("retrieval")).indices) > 0
    assert len(next(model.embed("retrieval")).indices) > 0
    assert not (path.parent / "ambient").exists()


def test_damage_and_failed_acquisition(resource):
    path, download = resource
    for contents in (None, b"truncated"):
        if contents:
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(contents)
        with pytest.raises(RuntimeError, match="missing or damaged"):
            sparse.get_model()
    download.assert_not_called()
    download.return_value = httpx.Response(
        200, content=b"invalid", request=httpx.Request("GET", "https://example.org")
    )
    with pytest.raises(RuntimeError, match="preparation failed"):
        sparse.prepare_model()
    assert path.read_bytes() == b"truncated"
