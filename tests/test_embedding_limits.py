# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from memflow.embedding_limits import (
    DEFAULT_EMBEDDING_MAX_TOKENS,
    EmbeddingInputTooLong,
    is_input_too_long,
)
from memflow.store import QdrantStore, VectorStore


def store(budget=10):
    result = object.__new__(QdrantStore)
    VectorStore.__init__(
        result,
        "model",
        "http://embedding/v1",
        "",
        2,
        query_instruction="Find skills",
        emb_max_tokens=budget,
        strict_embedding=True,
    )
    return result


def error(message="maximum context length is 10 tokens", code=None, status=400):
    response = httpx.Response(
        status,
        json={"error": {"message": message, "code": code}},
        request=httpx.Request("POST", "http://embedding/v1/embeddings"),
    )
    return httpx.HTTPStatusError(
        "request rejected", request=response.request, response=response
    )


def invoke(s, texts, asynchronous, batch, query=False):
    if batch:
        call = s._compute_embs_batch_async if asynchronous else s._compute_embs_batch
        result = call(texts, is_query=query)
    else:
        call = s._compute_emb_async if asynchronous else s._compute_emb
        result = call(texts[0], is_query=query)
    return asyncio.run(result) if asynchronous else result


def mock_http(post):
    client = MagicMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    client.post = AsyncMock(side_effect=post)
    return client


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("query", [False, True])
@pytest.mark.parametrize("text", ["short", "a" * 40, "한글코드" * 30])
def test_all_paths_send_identical_prefix(asynchronous, batch, query, text):
    s = store()
    captured = []

    def post(*args, **kwargs):
        value = kwargs["json"]["input"]
        captured.extend(value if isinstance(value, list) else [value])
        return httpx.Response(
            200,
            json={"data": [{"embedding": [1.0, 0.0]}]},
            request=httpx.Request("POST", "http://embedding"),
        )

    with (
        patch("memflow.store.httpx.post", side_effect=post),
        patch("memflow.store.httpx.AsyncClient", return_value=mock_http(post)),
    ):
        invoke(s, [text], asynchronous, batch, query)
    expected = (f"Instruct: Find skills\nQuery: {text}" if query else text)[:40]
    assert captured == [expected]


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "text, lengths", [("x" * 100, [40, 38, 36, 34]), ("한" * 20, [20, 19, 18, 17])]
)
def test_context_errors_shrink_even_below_estimated_budget(asynchronous, text, lengths):
    s = store()
    s._strict_embedding = False
    captured = []

    def embed(prefix, config):
        captured.append(prefix)
        raise error()

    name = "_embed_chunk_async" if asynchronous else "_embed_chunk"
    mock = (
        AsyncMock(side_effect=embed) if asynchronous else MagicMock(side_effect=embed)
    )
    with patch.object(s, name, mock), pytest.raises(EmbeddingInputTooLong):
        invoke(s, [text], asynchronous, False)
    assert [len(t) for t in captured] == lengths
    assert all(t == text[: len(t)] for t in captured)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_retry_succeeds_and_stops(asynchronous):
    s = store()
    name = "_embed_chunk_async" if asynchronous else "_embed_chunk"
    cls = AsyncMock if asynchronous else MagicMock
    mock = cls(side_effect=[error(), [1.0, 0.0]])
    with patch.object(s, name, mock):
        assert invoke(s, ["x" * 100], asynchronous, False) == [1.0, 0.0]
    assert mock.call_count == 2


@pytest.mark.parametrize(
    "exc",
    [
        error("invalid model"),
        error(status=401),
        error(status=500),
        error("request body too large", status=413),
    ],
)
@pytest.mark.parametrize("asynchronous", [False, True])
def test_unrelated_errors_do_not_shrink(exc, asynchronous):
    s = store()
    name = "_embed_chunk_async" if asynchronous else "_embed_chunk"
    cls = AsyncMock if asynchronous else MagicMock
    mock = cls(side_effect=exc)
    with patch.object(s, name, mock), pytest.raises(httpx.HTTPStatusError):
        invoke(s, ["x" * 100], asynchronous, False)
    assert mock.call_count == 1


@pytest.mark.parametrize("asynchronous", [False, True])
def test_failed_batch_reuses_original_query_once(asynchronous):
    s = store(20)
    captured = []

    def post(*args, **kwargs):
        value = kwargs["json"]["input"]
        captured.append(value)
        if isinstance(value, list) or len(value) > 76:
            raise error()
        return httpx.Response(
            200,
            json={"data": [{"embedding": [1.0, 0.0]}]},
            request=httpx.Request("POST", "http://embedding"),
        )

    with (
        patch("memflow.store.httpx.post", side_effect=post),
        patch("memflow.store.httpx.AsyncClient", return_value=mock_http(post)),
    ):
        assert invoke(s, ["x" * 100], asynchronous, True, True) == [[1.0, 0.0]]
    assert [len(v[0]) if isinstance(v, list) else len(v) for v in captured] == [
        80,
        80,
        76,
    ]
    assert all(
        (v[0] if isinstance(v, list) else v).count("Instruct:") == 1 for v in captured
    )


@pytest.mark.parametrize("asynchronous", [False, True])
def test_partial_response_cannot_publish_vectors_before_fallback(asynchronous):
    s = store()

    def post(*args, **kwargs):
        value = kwargs["json"]["input"]
        items = (
            [{"embedding": [9.0, 9.0]}, {}]
            if isinstance(value, list)
            else [{"embedding": [1.0, 0.0] if value == "a" else [0.0, 1.0]}]
        )
        return httpx.Response(
            200, json={"data": items}, request=httpx.Request("POST", "http://embedding")
        )

    with (
        patch("memflow.store.httpx.post", side_effect=post),
        patch("memflow.store.httpx.AsyncClient", return_value=mock_http(post)),
    ):
        assert invoke(s, ["a", "b"], asynchronous, True) == [[1.0, 0.0], [0.0, 1.0]]


def test_batch_vectors_honor_response_indices():
    s = store()
    data = {
        "data": [
            {"index": 1, "embedding": [0.0, 1.0]},
            {"index": 0, "embedding": [1.0, 0.0]},
        ]
    }
    assert s._batch_vectors(data, 2, {"dim": 2}) == [[1.0, 0.0], [0.0, 1.0]]
    data["data"][1]["index"] = 1
    with pytest.raises(ValueError):
        s._batch_vectors(data, 2, {"dim": 2})


@pytest.mark.parametrize("budget", [0, -1, True, 1.2, "bad"])
def test_invalid_explicit_budget_rejected(budget):
    with pytest.raises(ValueError, match="positive integer"):
        store(budget)


def test_shared_default_and_explicit_context_code():
    assert store(None)._get_max_tokens() == DEFAULT_EMBEDDING_MAX_TOKENS == 32768
    assert is_input_too_long(error("opaque", code="context_length_exceeded"))


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("batch", [False, True])
def test_tei_context_error_retries_to_endpoint_vector(asynchronous, batch):
    s = store(None)
    s._strict_embedding = False
    lengths = []

    def post(*args, **kwargs):
        value = kwargs["json"]["input"]
        texts = value if isinstance(value, list) else [value]
        lengths.extend(map(len, texts))
        if any(len(t) > 32768 for t in texts):
            return httpx.Response(
                422,
                json={
                    "message": "Input validation error: `inputs` must have less than 8192 tokens. Given: 8250",
                    "code": 422,
                    "type": "validation",
                },
                request=httpx.Request("POST", "http://embedding"),
            )
        return httpx.Response(
            200,
            json={"data": [{"embedding": [1.0, 0.0]}]},
            request=httpx.Request("POST", "http://embedding"),
        )

    with (
        patch("memflow.store.httpx.post", side_effect=post),
        patch("memflow.store.httpx.AsyncClient", return_value=mock_http(post)),
    ):
        result = invoke(s, ["x" * 33000], asynchronous, batch)
    assert result == ([[1.0, 0.0]] if batch else [1.0, 0.0])
    assert lengths == ([33000, 33000, 31350] if batch else [33000, 31350])


@pytest.mark.parametrize(
    "message",
    [
        "Input validation error: `inputs` must have less than 32 items. Given: 50",
        "Input validation error: `inputs` must have less than 8192 characters. Given: 8250",
        "Input validation error: batch must have less than 8192 tokens. Given: 8250",
    ],
)
def test_tei_other_validation_errors_are_not_token_limits(message):
    assert not is_input_too_long(error(message, status=422))


@pytest.mark.parametrize("batch_size", [1, 2])
def test_async_embedding_failure_waits_for_siblings(batch_size):
    async def run():
        s = store()
        s._strict_embedding = False
        started = asyncio.Event()
        failed = asyncio.Event()
        release = asyncio.Event()
        finished = []

        async def embed(text, **kwargs):
            if text == "bad":
                await started.wait()
                failed.set()
                raise EmbeddingInputTooLong("exhausted")
            started.set()
            await release.wait()
            finished.append(text)
            return [1.0, 0.0]

        def reject_batch(*args, **kwargs):
            raise error()

        with (
            patch.object(s, "_compute_emb_async", side_effect=embed),
            patch(
                "memflow.store.httpx.AsyncClient", return_value=mock_http(reject_batch)
            ),
        ):
            task = asyncio.create_task(
                s._compute_embs_batch_async(["bad", "slow"], batch_size=batch_size)
            )
            try:
                await asyncio.wait_for(failed.wait(), timeout=1)
                done, _ = await asyncio.wait({task}, timeout=0.02)
                assert not done, "Failure escaped while a sibling request was pending"
            finally:
                release.set()
                with pytest.raises(EmbeddingInputTooLong, match="exhausted"):
                    await task
            assert finished == ["slow"]

    asyncio.run(run())


@pytest.mark.parametrize(
    "value, expected", [(None, 32768), ("", 32768), ("8192", 8192)]
)
def test_sdk_environment_token_budget(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("VECTOR_EMBEDDING_MAX_TOKENS", raising=False)
    else:
        monkeypatch.setenv("VECTOR_EMBEDDING_MAX_TOKENS", value)
    with patch.object(QdrantStore, "_init_collection"):
        s = QdrantStore(emb_api_base="http://embedding")
    assert s._get_max_tokens() == expected


@pytest.mark.parametrize("value", ["0", "-1", "bad", "1.5", " "])
def test_invalid_environment_budget_fails_before_collection_access(monkeypatch, value):
    monkeypatch.setenv("VECTOR_EMBEDDING_MAX_TOKENS", value)
    with patch.object(QdrantStore, "_init_collection") as initialize:
        with pytest.raises(ValueError, match="VECTOR_EMBEDDING_MAX_TOKENS"):
            QdrantStore(emb_api_base="http://embedding")
    initialize.assert_not_called()


def test_explicit_budget_overrides_invalid_environment(monkeypatch):
    monkeypatch.setenv("VECTOR_EMBEDDING_MAX_TOKENS", "bad")
    with patch.object(QdrantStore, "_init_collection"):
        s = QdrantStore(emb_api_base="http://embedding", emb_max_tokens=1024)
    assert s._get_max_tokens() == 1024
