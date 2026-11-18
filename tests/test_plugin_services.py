# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Plugin service policies, including zero read-path provisioning calls."""

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
from qdrant_client import QdrantClient, models

from memflow.embedding_limits import (
    DEFAULT_EMBEDDING_MAX_TOKENS,
    EmbeddingInputTooLong,
)
from memflow.plugin_config import ConfigurationError, PluginSettings
from memflow.plugin_services import (
    ServiceError,
    create_plugin_manager,
    service_status,
    strict_embedding,
)


@pytest.fixture
def values():
    return {
        "qdrant_url": "http://qdrant:6333",
        "embedding_base_url": "http://embedding/v1",
        "embedding_model": "model '$(touch /tmp/never)'",
        "embedding_dimensions": "3",
    }


@pytest.fixture
def settings(values):
    return PluginSettings.from_values(values)


@pytest.mark.parametrize(
    "transport,prefix", [("hook", "CLAUDE_PLUGIN_OPTION_"), ("mcp", "MEMFLOW_PLUGIN_")]
)
def test_configuration_transports_ignore_legacy_credentials(values, transport, prefix):
    env = {prefix + k.upper(): v for k, v in values.items()}
    env.update(QDRANT_API_KEY="secret", VECTOR_EMBEDDING_API_KEY="secret")
    settings = PluginSettings.from_environment(transport, env)
    assert settings.qdrant_api_key == settings.embedding_api_key == ""
    assert settings.embedding_model == values["embedding_model"]
    assert settings.qdrant_collection == "memflow_skills"
    assert settings.embedding_max_tokens == DEFAULT_EMBEDDING_MAX_TOKENS == 32768


@pytest.mark.parametrize(
    "transport,prefix", [("hook", "CLAUDE_PLUGIN_OPTION_"), ("mcp", "MEMFLOW_PLUGIN_")]
)
@pytest.mark.parametrize("configured", [None, "8192"])
def test_embedding_limit_transport_ignores_legacy_tuning(
    values, transport, prefix, configured
):
    env = {prefix + k.upper(): v for k, v in values.items()}
    env["VECTOR_EMBEDDING_MAX_TOKENS"] = "secret"
    other_prefix = "MEMFLOW_PLUGIN_" if transport == "hook" else "CLAUDE_PLUGIN_OPTION_"
    env[other_prefix + "EMBEDDING_MAX_TOKENS"] = "secret"
    if configured is not None:
        env[prefix + "EMBEDDING_MAX_TOKENS"] = configured
    settings = PluginSettings.from_environment(transport, env)
    assert settings.embedding_max_tokens == (8192 if configured else 32768)


@pytest.mark.parametrize("limit", ["1", "8192", 32768])
def test_embedding_limit_accepts_positive_integers(values, limit):
    settings = PluginSettings.from_values({**values, "embedding_max_tokens": limit})
    assert settings.embedding_max_tokens == int(limit)


@pytest.mark.parametrize(
    "bad", ["0", "-1", "3.5", "NaN", "Infinity", "secret", "", True, 2.5, None]
)
def test_invalid_embedding_limit_is_sanitized(values, bad):
    with pytest.raises(ConfigurationError, match="embedding_max_tokens") as caught:
        PluginSettings.from_values({**values, "embedding_max_tokens": bad})
    assert "secret" not in str(caught.value)


@pytest.mark.parametrize(
    "key,value",
    [
        ("qdrant_url", "http://user:secret@host"),
        ("qdrant_url", "http://host?secret=value"),
        ("qdrant_url", "file:///secret"),
        ("embedding_base_url", "https://host:secret"),
        ("embedding_model", " "),
        ("embedding_dimensions", "0"),
        ("embedding_dimensions", "-1"),
        ("embedding_dimensions", "2.5"),
        ("embedding_dimensions", "NaN"),
        ("embedding_dimensions", "Infinity"),
        ("embedding_dimensions", "secret"),
        ("qdrant_collection", "../secret"),
        ("qdrant_api_key", "secret\nheader"),
    ],
)
def test_invalid_config_is_sanitized(values, key, value):
    values[key] = value
    with pytest.raises(ConfigurationError) as caught:
        PluginSettings.from_values(values)
    assert "secret" not in str(caught.value)


@pytest.mark.parametrize(
    "key",
    ["qdrant_url", "embedding_base_url", "embedding_model", "embedding_dimensions"],
)
def test_required_config_cannot_fall_back_to_environment(values, key):
    values.pop(key)
    with pytest.raises(ConfigurationError):
        PluginSettings.from_values(values)


def test_optional_credentials_remain_literal_and_out_of_repr(values):
    key = "secret'\"$(touch /tmp/never)"
    settings = PluginSettings.from_values(
        {**values, "embedding_api_key": key, "embedding_dimensions": "3.0"}
    )
    assert settings.embedding_api_key == key
    assert settings.embedding_dimensions == 3
    assert key not in repr(settings)


@pytest.fixture
def services():
    qdrant = MagicMock(spec=QdrantClient)
    qdrant.collection_exists.return_value = True
    qdrant.get_collection.return_value = SimpleNamespace(
        config=SimpleNamespace(
            params=SimpleNamespace(
                vectors=models.VectorParams(size=3, distance="Cosine"),
                sparse_vectors=None,
            )
        )
    )
    qdrant.scroll.return_value = ([], None)
    qdrant.retrieve.return_value = []
    qdrant.query_points.return_value = SimpleNamespace(points=[])
    requests = []
    response_vector = [1.0, 2.0, 3.0]
    real_client = httpx.Client

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={"data": [{"embedding": response_vector}]})

    with (
        patch("memflow.plugin_services.QdrantClient", return_value=qdrant),
        patch("qdrant_client.QdrantClient", return_value=qdrant),
        patch(
            "memflow.plugin_services.httpx.Client",
            side_effect=lambda **kw: real_client(
                transport=httpx.MockTransport(respond), **kw
            ),
        ),
    ):
        yield qdrant, requests, response_vector


def assert_no_mutation(client):
    client.create_collection.assert_not_called()
    client.create_payload_index.assert_not_called()
    client.upsert.assert_not_called()


@pytest.mark.parametrize("exists", [False, True])
def test_health_and_reads_do_not_provision(settings, services, exists):
    client, requests, _ = services
    client.collection_exists.return_value = exists
    report = service_status(settings)
    client.close.assert_called_once()
    assert report["qdrant"]["state"] == ("ready" if exists else "missing")
    assert report["embedding"]["state"] == "ready"
    manager = create_plugin_manager(settings)
    if exists:
        assert manager.list_skills() == []
        assert manager.store.get("missing") is None
        assert manager.search_skills("task") == []
    else:
        assert manager is None
    assert all("authorization" not in r.headers for r in requests)
    assert_no_mutation(client)


@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("operation", ["read", "sync"])
def test_manager_reuses_checked_collection_schema(settings, services, named, operation):
    client, _, _ = services
    if named:
        client.get_collection.return_value.config.params.vectors = {
            "dense": models.VectorParams(size=3, distance="Cosine")
        }
    manager = create_plugin_manager(settings, operation=operation)
    assert manager.search_skills("task") == []
    client.collection_exists.assert_called_once_with(settings.qdrant_collection)
    client.get_collection.assert_called_once_with(settings.qdrant_collection)
    assert client.query_points.call_args.kwargs.get("using") == (
        "dense" if named else None
    )
    assert_no_mutation(client)


def test_dense_mode_retains_existing_multivector_reads(settings, services):
    client, _, _ = services
    params = client.get_collection.return_value.config.params
    params.vectors = {
        "dense": models.VectorParams(
            size=3,
            distance="Cosine",
            multivector_config=models.MultiVectorConfig(comparator="max_sim"),
        )
    }
    assert create_plugin_manager(settings, operation="sync").search_skills("task") == []
    params.sparse_vectors = {"sparse": models.SparseVectorParams(modifier="idf")}
    assert create_plugin_manager(settings).search_skills("task") == []
    with pytest.raises(ServiceError, match="compatible dense or BM25 hybrid"):
        create_plugin_manager(settings, operation="sync")
    assert_no_mutation(client)


@pytest.mark.parametrize("sparse_name", ["sparse", "other_sparse"])
def test_incompatible_sparse_schema_is_read_only_in_dense_mode(
    settings, services, sparse_name
):
    client, _, _ = services
    params = client.get_collection.return_value.config.params
    params.vectors = {"dense": models.VectorParams(size=3, distance="Cosine")}
    params.sparse_vectors = {sparse_name: models.SparseVectorParams()}
    assert create_plugin_manager(settings).search_skills("task") == []
    for operation in ("add", "sync"):
        with pytest.raises(ServiceError, match="compatible dense or BM25 hybrid"):
            create_plugin_manager(settings, operation=operation)
    assert_no_mutation(client)


@pytest.mark.parametrize("operation", ["read", "add", "sync"])
def test_incompatible_collection_is_rejected_before_mutation(
    settings, services, operation
):
    client, _, _ = services
    client.get_collection.return_value.config.params.vectors.size = 5
    with pytest.raises(ServiceError, match="incompatible"):
        create_plugin_manager(settings, operation=operation)
    assert_no_mutation(client)


def test_only_add_provisions_after_validation(settings, services):
    client, _, _ = services
    client.collection_exists.return_value = False
    with pytest.raises(ServiceError, match="existing"):
        create_plugin_manager(settings, operation="sync")
    assert_no_mutation(client)
    create_plugin_manager(settings, operation="add")
    client.create_collection.assert_called_once()
    assert client.create_payload_index.call_count == 2


@pytest.mark.parametrize("vector", [[], [1], [0, 0, 0], [True, 1, 2], ["secret", 2, 3]])
def test_bad_embedding_never_creates_a_collection(settings, services, vector):
    client, _, output = services
    output[:] = vector
    client.collection_exists.return_value = False
    with pytest.raises(ServiceError, match="invalid vector"):
        create_plugin_manager(settings, operation="add")
    assert_no_mutation(client)


def test_dimension_reduction_and_literal_auth(settings, services):
    _, requests, output = services
    output[:] = [3, 4, 0, 8]
    key = "secret'\"$()"
    vector = strict_embedding(replace(settings, embedding_api_key=key), "diagnostic")
    assert vector == [0.6, 0.8, 0]
    assert requests[0].headers["Authorization"] == f"Bearer {key}"


@pytest.mark.parametrize("vector", [[3, 4, 0], [3, 4, 0, 8]])
def test_status_reports_original_and_effective_embedding_dimensions(
    settings, services, vector
):
    client, requests, output = services
    output[:] = vector
    report = service_status(settings)
    assert report["embedding"] == {
        "state": "ready",
        "dimensions": 3,
        "source_dimensions": len(vector),
        "dimension_reduction_applied": len(vector) > 3,
    }
    assert len(requests) == 1
    assert_no_mutation(client)


@pytest.mark.parametrize(
    "code,expected",
    [
        (401, "authentication_failed"),
        (403, "authentication_failed"),
        (400, "unavailable"),
        (422, "unavailable"),
        (500, "unavailable"),
    ],
)
def test_embedding_http_failure_is_sanitized(settings, code, expected):
    response = httpx.Response(
        code, text="secret", request=httpx.Request("POST", "http://secret")
    )
    with (
        patch("memflow.plugin_services.httpx.Client") as client,
        patch(
            "memflow.plugin_services.collection_health", return_value={"state": "ready"}
        ),
    ):
        client.return_value.__enter__.return_value.post.return_value = response
        report = service_status(settings)
    assert report["embedding"]["state"] == expected
    assert "secret" not in str(report)


@pytest.mark.parametrize("code", [400, 422])
def test_embedding_token_limit_error_is_typed_and_sanitized(settings, code):
    response = httpx.Response(
        code,
        json={
            "error": {
                "code": "context_length_exceeded",
                "message": "Input exceeds the maximum context length: secret input.",
            }
        },
        request=httpx.Request("POST", "http://secret"),
    )
    with patch("memflow.plugin_services.httpx.Client") as client:
        post = client.return_value.__enter__.return_value.post
        post.return_value = response
        with pytest.raises(EmbeddingInputTooLong) as caught:
            strict_embedding(settings, "private skill content")
        post.assert_called_once()
        client.assert_called_once_with(timeout=5.0, trust_env=False)
    assert str(caught.value) == "Embedding input exceeds the token limit."
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__ is True


@pytest.mark.parametrize(
    "error,expected",
    [
        (httpx.ConnectError("secret"), "unavailable"),
        (httpx.ReadTimeout("secret"), "timeout"),
    ],
)
def test_embedding_transport_failures_remain_service_errors(settings, error, expected):
    with patch("memflow.plugin_services.httpx.Client") as client:
        client.return_value.__enter__.return_value.post.side_effect = error
        with pytest.raises(ServiceError) as caught:
            strict_embedding(settings, "private skill content")
        client.assert_called_once_with(timeout=5.0, trust_env=False)
    assert caught.value.code == expected
    assert "secret" not in str(caught.value)


def test_add_fails_visibly_if_embedding_fails_after_health(
    settings, services, tmp_path
):
    client, _, output = services
    manager = create_plugin_manager(settings, operation="sync")
    source = tmp_path / "SKILL.md"
    source.write_text("---\nname: test\ndescription: test\n---\nBody")
    output[:] = [1]
    with pytest.raises(ServiceError):
        manager.add_skill(source)
    assert_no_mutation(client)


def test_plugin_manager_never_loads_dotenv_or_inherited_tuning(
    settings, services, monkeypatch
):
    for key in (
        "QDRANT_API_KEY",
        "VECTOR_EMBEDDING_API_KEY",
        "VECTOR_EMBEDDING_DIMENSIONS",
        "VECTOR_EMBEDDING_MAX_TOKENS",
        "MEMFLOW_HYBRID_RRF_K",
        "MEMFLOW_RERANKER_FETCH_TOP_K",
        "MEMFLOW_RERANKER_CE_TOP_K",
        "MEMFLOW_RERANKER_LLM_TOP_K",
    ):
        monkeypatch.setenv(key, "secret")
    monkeypatch.setenv("MEMFLOW_HYBRID_SEARCH_ENABLED", "on")
    monkeypatch.setenv("MEMFLOW_RERANKER_PIPELINE", "ce_llm")
    with patch("memflow.manager._load_env_file", side_effect=AssertionError("dotenv")):
        manager = create_plugin_manager(settings)
    assert manager.store._api_key is None
    assert manager.store._emb_api_key == ""
    assert manager.store._emb_dim == 3
    assert manager.store._emb_max_tokens == DEFAULT_EMBEDDING_MAX_TOKENS
    assert not manager._hybrid_search_enabled
    with patch.object(manager, "_get_rerank_pipeline", side_effect=AssertionError):
        assert manager.search_skills("task", top_k=3) == []
    assert services[0].query_points.call_args.kwargs["limit"] == 3
    assert_no_mutation(services[0])


@pytest.mark.parametrize(
    "name", ["skill_max_bytes", "skill_max_files", "qdrant_max_request_bytes"]
)
@pytest.mark.parametrize("bad", ["0", "-1", "3.5", "bad", ""])
def test_invalid_bundle_configuration(values, name, bad):
    with pytest.raises(ConfigurationError, match=name):
        PluginSettings.from_values({**values, name: bad})


@pytest.mark.parametrize(
    "transport,prefix", [("hook", "CLAUDE_PLUGIN_OPTION_"), ("mcp", "MEMFLOW_PLUGIN_")]
)
def test_environment_passes_limits_to_runtime(values, monkeypatch, transport, prefix):
    import memflow.plugin_services as services
    from memflow.bundles import BundleLimits

    env = {
        prefix + k.upper(): v
        for k, v in {
            **values,
            "embedding_max_tokens": "8192",
            "skill_max_bytes": "20",
            "skill_max_files": "2",
            "qdrant_max_request_bytes": "500",
        }.items()
    }
    settings = PluginSettings.from_environment(transport, env)
    monkeypatch.setattr(
        services,
        "_inspect_collection",
        lambda s: ({"readable": True, "state": "ready"}, None),
    )
    monkeypatch.setattr(services.QdrantStore, "_init_collection", lambda self: None)
    manager = create_plugin_manager(settings)
    assert manager.bundle_limits == BundleLimits(20, 2)
    assert manager.store._max_request_bytes == 500
    assert manager.store._emb_max_tokens == 8192


def test_status_reports_token_limit_error(settings):
    with (
        patch(
            "memflow.plugin_services.collection_health", return_value={"state": "ready"}
        ),
        patch(
            "memflow.plugin_services._embedding_result",
            side_effect=EmbeddingInputTooLong("safe"),
        ),
    ):
        report = service_status(settings)
    assert report["embedding"]["state"] == "input_too_long"


def test_plugin_retries_tei_context_error(settings):
    from memflow.plugin_services import _PluginStore
    from memflow.store import VectorStore

    store = object.__new__(_PluginStore)
    store._settings = settings
    VectorStore.__init__(
        store,
        settings.embedding_model,
        settings.embedding_base_url,
        settings.embedding_api_key,
        settings.embedding_dimensions,
        emb_max_tokens=32768,
        strict_embedding=True,
    )
    lengths = []

    def post(*args, **kwargs):
        length = len(kwargs["json"]["input"])
        lengths.append(length)
        if length > 32768:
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
            json={"data": [{"embedding": [1.0] * settings.embedding_dimensions}]},
            request=httpx.Request("POST", "http://embedding"),
        )

    with patch("memflow.plugin_services.httpx.Client") as client:
        client.return_value.__enter__.return_value.post.side_effect = post
        assert store._compute_emb("x" * 33000) == [1.0] * settings.embedding_dimensions
    assert lengths == [33000, 31350]


@pytest.mark.parametrize(
    "transport,prefix", [("hook", "CLAUDE_PLUGIN_OPTION_"), ("mcp", "MEMFLOW_PLUGIN_")]
)
def test_search_mode_transports(values, transport, prefix):
    env = {prefix + key.upper(): value for key, value in values.items()}
    env[prefix + "SEARCH_MODE"] = "hybrid"
    assert PluginSettings.from_environment(transport, env).search_mode == "hybrid"
    env[prefix + "SEARCH_MODE"] = "invalid"
    with pytest.raises(ConfigurationError, match="search_mode"):
        PluginSettings.from_environment(transport, env)
    del env[prefix + "SEARCH_MODE"]
    env["MEMFLOW_HYBRID_SEARCH_ENABLED"] = "on"
    assert PluginSettings.from_environment(transport, env).search_mode == "dense"


@pytest.mark.parametrize("mode", ["sparse", "HYBRID", "", True, None])
def test_search_mode_rejects_unknown_values(values, mode):
    with pytest.raises(ConfigurationError, match="search_mode"):
        PluginSettings.from_values({**values, "search_mode": mode})


def hybrid_schema(client):
    params = client.get_collection.return_value.config.params
    params.vectors = {"dense": models.VectorParams(size=3, distance="Cosine")}
    params.sparse_vectors = {"sparse": models.SparseVectorParams(modifier="idf")}
    return params


@pytest.mark.parametrize(
    "prompt,indices,score,score_kind",
    [
        ("the", [], 0.6, "dense_cosine_similarity"),
        ("deploy", [7], 1.0, "hybrid_retrieval_score"),
    ],
)
def test_hybrid_score_kind_matches_query_in_both_plugins(
    values, services, tmp_path, monkeypatch, prompt, indices, score, score_kind
):
    from memflow.claude_hook import run_hook
    from memflow.remote_server import RemoteSettings, create_server
    from tests.test_claude_hook import _catalog_config_path, _hook_input
    from tests.test_mcp_server import _skill_record

    client, requests, _ = services
    hybrid_schema(client)
    record = _skill_record()
    client.query_points.return_value.points = [
        SimpleNamespace(id=record.id, payload=vars(record), score=0.6)
    ]
    model = MagicMock()
    model.query_embed.return_value = [
        SimpleNamespace(indices=indices, values=[1.0] * len(indices))
    ]
    monkeypatch.setattr("memflow.plugin_services.get_model", lambda: model)
    monkeypatch.setattr("memflow.remote_server.prepare_model", lambda: None)
    values["search_mode"] = "hybrid"
    for key, value in values.items():
        monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_" + key.upper(), value)
    monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_DEBUG", "true")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    retrieval = {"include_cwd_in_query": False}
    config = _catalog_config_path(tmp_path, retrieval=retrieval)
    run_hook(_hook_input(prompt), config_path=config)
    log = next((tmp_path / "memflow/debug").glob("*.jsonl"))
    catalog = json.loads(log.read_text().splitlines()[-1])

    server = create_server(
        RemoteSettings(PluginSettings.from_values(values), retrieval=retrieval)
    )
    response = asyncio.run(
        server.call_tool("retrieve_context", {"prompt": prompt, "include_scores": True})
    )
    row = json.loads(response[0].text)["skills"][0]
    assert catalog["skills"][0]["score"] == row["score"] == score
    assert catalog["score_kind"] == row["score_kind"] == score_kind
    assert (
        model.query_embed.call_count
        == client.query_points.call_count
        == len(requests)
        == 2
    )


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
@pytest.mark.parametrize("operation", ["add", "sync"])
def test_hybrid_writes_both_vectors_in_either_search_mode(
    settings, services, mode, operation
):
    from memflow.models import SkillRecord

    client, _, _ = services
    hybrid_schema(client)
    client.upsert.return_value = SimpleNamespace(status="completed")
    model = MagicMock()
    model.embed.return_value = [SimpleNamespace(indices=[7], values=[1.5])]
    with patch("memflow.plugin_services.get_model", return_value=model):
        manager = create_plugin_manager(
            replace(settings, search_mode=mode), operation=operation
        )
        manager.add(SkillRecord(title="deploy", content="deployment procedure"))
    vectors = client.upsert.call_args.kwargs["points"][0].vector
    assert set(vectors) == {"dense", "sparse"}
    assert vectors["sparse"].indices == [7]
    assert vectors["sparse"].values == [1.5]
    if operation == "sync":
        client.create_collection.assert_not_called()
        client.create_payload_index.assert_not_called()


@pytest.mark.parametrize("operation", ["read", "add", "sync"])
def test_hybrid_rejects_dense_collection_without_fallback(
    settings, services, operation
):
    client, _, _ = services
    with pytest.raises(ServiceError) as caught:
        create_plugin_manager(
            replace(settings, search_mode="hybrid"), operation=operation
        )
    assert caught.value.code == "hybrid_schema_required"
    client.query_points.assert_not_called()
    assert_no_mutation(client)


@pytest.mark.parametrize("initially_exists", [True, False])
def test_add_reports_schema_changed_before_provisioning(
    settings, services, initially_exists
):
    client, _, _ = services
    dense = client.get_collection.return_value
    hybrid = SimpleNamespace(
        config=SimpleNamespace(
            params=SimpleNamespace(
                vectors={"dense": models.VectorParams(size=3, distance="Cosine")},
                sparse_vectors={"sparse": models.SparseVectorParams(modifier="idf")},
            )
        )
    )
    client.collection_exists.side_effect = [initially_exists, True]
    client.get_collection.side_effect = [hybrid, dense] if initially_exists else [dense]
    with pytest.raises(ServiceError, match="Select dense mode") as error:
        create_plugin_manager(replace(settings, search_mode="hybrid"), operation="add")
    assert error.value.code == "hybrid_schema_required"
    assert_no_mutation(client)


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_missing_collection_uses_selected_schema_only_on_add(settings, services, mode):
    client, _, _ = services
    client.collection_exists.return_value = False
    settings = replace(settings, search_mode=mode)
    assert create_plugin_manager(settings) is None
    assert_no_mutation(client)
    with patch("memflow.plugin_services.get_model"):
        create_plugin_manager(settings, operation="add")
    schema = client.create_collection.call_args.kwargs
    if mode == "hybrid":
        assert set(schema["vectors_config"]) == {"dense"}
        assert schema["sparse_vectors_config"]["sparse"].modifier == "idf"
    else:
        assert schema["sparse_vectors_config"] is None


@pytest.mark.parametrize("extra", ["dense", "sparse"])
def test_hybrid_writes_protect_other_named_vectors(settings, services, extra):
    client, _, _ = services
    params = hybrid_schema(client)
    if extra == "dense":
        params.vectors["other"] = models.VectorParams(size=3, distance="Cosine")
    else:
        params.sparse_vectors["other"] = models.SparseVectorParams()
    with pytest.raises(ServiceError) as caught:
        create_plugin_manager(replace(settings, search_mode="hybrid"), operation="sync")
    assert caught.value.code == "read_only_schema"
    assert_no_mutation(client)


def test_hybrid_manager_ignores_ambient_tuning(settings, services, monkeypatch):
    client, _, _ = services
    hybrid_schema(client)
    for key in (
        "MEMFLOW_HYBRID_RRF_K",
        "MEMFLOW_HYBRID_RRF_WEIGHTS",
        "MEMFLOW_HYBRID_DENSE_SEARCH_TOP_K",
        "MEMFLOW_HYBRID_SPARSE_SEARCH_TOP_K",
        "MEMFLOW_HYBRID_RRF_TOP_K",
        "QDRANT_SPARSE_MODEL",
        "FASTEMBED_CACHE_PATH",
    ):
        monkeypatch.setenv(key, "secret")
    monkeypatch.setenv("MEMFLOW_RERANKER_PIPELINE", "ce_llm")
    model = MagicMock()
    model.query_embed.return_value = [SimpleNamespace(indices=[7], values=[1.0])]
    with patch("memflow.plugin_services.get_model", return_value=model):
        manager = create_plugin_manager(replace(settings, search_mode="hybrid"))
        assert manager.search_skills("deploy", top_k=20) == []
    kwargs = client.query_points.call_args.kwargs
    assert client.query_points.call_count == 1
    assert kwargs["limit"] == 100
    assert kwargs["query"].rrf.weights == [0.6, 0.4]
    assert kwargs["query"].rrf.k == 60
    assert [p.limit for p in kwargs["prefetch"]] == [200, 200]
    assert manager._reranker_pipeline == "none"
    assert_no_mutation(client)


def test_sparse_resource_failure_prevents_provisioning(settings, services):
    client, _, _ = services
    client.collection_exists.return_value = False
    with patch("memflow.plugin_services.get_model", side_effect=RuntimeError("secret")):
        with pytest.raises(ServiceError) as caught:
            create_plugin_manager(
                replace(settings, search_mode="hybrid"), operation="add"
            )
    assert "secret" not in str(caught.value)
    assert_no_mutation(client)
