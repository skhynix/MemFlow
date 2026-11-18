# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""HTTP service boundaries, retrieval policy and fail-open behavior."""

import asyncio
import json
import threading
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import anyio
import pytest
from starlette.testclient import TestClient

from memflow.manager import MemFlow
from memflow.models import SearchResult
from memflow.plugin_config import ConfigurationError, PluginSettings
from memflow.remote_server import RemoteSettings, _bounded, create_server
from tests.fakes import FakeSkillStore
from tests.test_mcp_server import _skill_record


@pytest.fixture
def settings(monkeypatch):
    monkeypatch.setattr("memflow.remote_server.prepare_model", Mock())
    return RemoteSettings(
        PluginSettings.from_values(
            {
                "qdrant_url": "http://localhost:6333",
                "embedding_base_url": "http://localhost:8001/v1",
                "embedding_model": "test",
                "embedding_dimensions": "3",
            }
        )
    )


@pytest.fixture
def backend(monkeypatch):
    store = FakeSkillStore()
    store._client = Mock()
    record = _skill_record()
    record.user_id = "another-member"
    store.add(record)
    store.search_results = [SearchResult(skill=record, score=0.9)]
    manager = MemFlow(store=store, use_env=False)
    factory = Mock(return_value=manager)
    monkeypatch.setattr("memflow.remote_server.create_plugin_manager", factory)
    return SimpleNamespace(store=store, record=record, manager=manager, factory=factory)


def call(server, name, arguments=None):
    return asyncio.run(server.call_tool(name, arguments or {}))


def test_server_requires_prepared_resources_before_serving(settings, monkeypatch):
    prepare = Mock(side_effect=RuntimeError("BM25 preparation failed"))
    monkeypatch.setattr("memflow.remote_server.prepare_model", prepare)
    with pytest.raises(RuntimeError, match="preparation failed"):
        create_server(settings)
    prepare.assert_called_once_with()


def test_remote_tools_exclude_writes_and_native_catalog(settings):
    server = create_server(settings)
    tools = asyncio.run(server.list_tools())
    assert {t.name for t in tools} == {
        "retrieve_context",
        "read_skill",
        "list_skills",
        "status",
    }
    assert all(t.annotations.readOnlyHint for t in tools)


def test_pending_read_has_no_ready_root_or_body(settings, backend):
    _, result = call(
        create_server(settings), "read_skill", {"skill_id": backend.record.id}
    )
    assert result["status"] == "requires_local_restore"
    assert result["id"] == backend.record.id
    assert not {"skill_root", "content", "bundle"} & result.keys()
    assert not result["download_path"].startswith(("http", "/"))
    backend.factory.assert_called_once_with(settings.backend)
    backend.store._client.close.assert_called_once()


def test_http_mcp_and_bundle_delivery(settings, backend):
    server = create_server(settings)
    with TestClient(
        server.streamable_http_app(), base_url="http://localhost"
    ) as client:
        headers = {"Accept": "application/json, text/event-stream"}
        response = client.post(
            "/mcp",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "1"},
                },
            },
        )
        assert response.status_code == 200
        response = client.post(
            "/mcp",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "read_skill",
                    "arguments": {"skill_id": backend.record.id},
                },
            },
        )
        result = response.json()["result"]
        pending = json.loads(result["content"][0]["text"])
        assert pending["status"] == "requires_local_restore"
        downloaded = client.get("/" + pending["download_path"])
        assert downloaded.status_code == 200
        assert downloaded.headers["cache-control"] == "no-store"
        payload = downloaded.json()
        assert payload == {
            "id": backend.record.id,
            "name": "commit-craft",
            "content": backend.record.content,
            "trust_mode": "instruction",
            "bundle": backend.record.bundle,
        }
        assert "skill_root" not in payload
        assert (
            client.get(
                "/bundles",
                params={"skill_id": backend.record.id},
                headers={"host": "untrusted.test"},
            ).status_code
            == 421
        )


@pytest.mark.parametrize(
    "fault", ["missing", "wrong_id", "blocked", "blocked_mode", "no_bundle", "corrupt"]
)
def test_read_and_download_reject_invalid_records(settings, backend, fault):
    if fault == "missing":
        backend.store.records.clear()
    elif fault == "wrong_id":
        backend.store.records[backend.record.id] = replace(
            backend.record, id="different"
        )
    elif fault in {"blocked", "blocked_mode"}:
        backend.record.metadata["governance"][
            "mode" if fault == "blocked_mode" else "trust_state"
        ] = "blocked"
    elif fault == "no_bundle":
        backend.record.bundle = None
    else:
        backend.record.bundle["files"][0]["data"] = "AAAA"
    server = create_server(settings)
    with pytest.raises(Exception):
        call(server, "read_skill", {"skill_id": backend.record.id})
    with TestClient(
        server.streamable_http_app(), base_url="http://localhost"
    ) as client:
        response = client.get("/bundles", params={"skill_id": backend.record.id})
        assert response.status_code == (403 if fault.startswith("blocked") else 404)
        assert "skill_root" not in response.text


def test_shared_catalog_omits_body_bundle_and_client_filesystem(
    settings, backend, monkeypatch
):
    search = Mock(wraps=backend.manager.search_skills)
    monkeypatch.setattr(backend.manager, "search_skills", search)
    content = call(
        create_server(settings),
        "retrieve_context",
        {"prompt": "commit craft", "cwd": "/client/only"},
    )
    result = json.loads(content[0].text)
    catalog = result["hook_output"]["hookSpecificOutput"]["additionalContext"]
    assert "commit-craft" in catalog
    assert backend.record.content not in catalog
    assert "/private/source" not in catalog
    assert "bundle" not in catalog
    assert search.call_args.kwargs["user_id"] is None
    assert "/client/only" in search.call_args.args[0]
    listed = call(create_server(settings), "list_skills")[1]
    assert "SKILL.md" not in json.dumps(listed)
    assert "bundle" not in json.dumps(listed)


@pytest.mark.parametrize("slow", [False, True])
def test_retrieval_failure_returns_empty_hook_output(settings, backend, slow):
    def fail(*args, **kwargs):
        if slow:
            time.sleep(0.1)
        raise RuntimeError("private backend details")

    backend.manager.search_skills = fail
    server = create_server(replace(settings, retrieval_timeout_seconds=0.01))
    content = call(server, "retrieve_context", {"prompt": "task"})
    assert json.loads(content[0].text) == {"hook_output": {}}


def test_backend_capacity_survives_response_timeouts():
    slots = threading.BoundedSemaphore(2)
    release = threading.Event()
    finished = [threading.Event(), threading.Event()]
    calls = []

    def backend(index):
        calls.append(index)
        try:
            assert release.wait(3)
        finally:
            finished[index].set()

    async def request(index):
        with pytest.raises(TimeoutError):
            await _bounded(lambda: backend(index), 0.1, slots)

    async def check():
        try:
            async with anyio.create_task_group() as group:
                for index in range(2):
                    group.start_soon(request, index)
            assert sorted(calls) == [0, 1]
            for _ in range(3):
                with pytest.raises(RuntimeError, match="busy"):
                    await _bounded(lambda: calls.append("excess"), 0.5, slots)
            assert sorted(calls) == [0, 1]
        finally:
            release.set()
            with anyio.fail_after(2):
                while not all(event.is_set() for event in finished):
                    await anyio.sleep(0.01)
        assert await _bounded(lambda: "available", 0.5, slots) == "available"

    anyio.run(check)


def test_backend_capacity_recovers_after_queue_cancellation_and_failure():
    async def check():
        slots = threading.BoundedSemaphore(1)
        limiter = anyio.to_thread.current_default_thread_limiter()
        limiter.total_tokens = 1
        busy_worker = object()
        await limiter.acquire_on_behalf_of(busy_worker)
        try:
            with pytest.raises(TimeoutError):
                await _bounded(lambda: pytest.fail("cancelled work ran"), 0.02, slots)
        finally:
            limiter.release_on_behalf_of(busy_worker)

        def fail():
            raise ValueError("backend failed")

        with pytest.raises(ValueError, match="backend failed"):
            await _bounded(fail, 0.5, slots)
        assert await _bounded(lambda: "available", 0.5, slots) == "available"

    anyio.run(check)


def http_tool(client, name, arguments=None):
    response = client.post(
        "/mcp",
        headers={"Accept": "application/json, text/event-stream"},
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments or {}},
        },
    )
    assert response.status_code == 200
    return response.json()["result"]


@pytest.mark.parametrize("failure", ["backend", "timeout", "empty"])
def test_debug_retrieval_reports_sanitized_errors_over_mcp(settings, backend, failure):
    def fail(*args, **kwargs):
        if failure == "timeout":
            time.sleep(0.05)
        raise RuntimeError("PRIVATE_BACKEND_DETAILS")

    if failure == "empty":
        backend.store.search_results = []
    else:
        backend.manager.search_skills = fail
    server = create_server(replace(settings, retrieval_timeout_seconds=0.01))
    with TestClient(
        server.streamable_http_app(), base_url="http://localhost"
    ) as client:
        result = http_tool(
            client, "retrieve_context", {"prompt": "task", "include_scores": True}
        )
    assert result["isError"] == (failure != "empty")
    if failure == "empty":
        assert json.loads(result["content"][0]["text"]) == {
            "hook_output": {},
            "skills": [],
        }
    else:
        assert "Catalog retrieval failed" in result["content"][0]["text"]
    assert "PRIVATE_BACKEND_DETAILS" not in json.dumps(result)


def test_capacity_rejections_report_busy_without_backend_access(
    settings, backend, monkeypatch
):
    release = threading.Event()
    closed = threading.Event()

    def occupy(_settings):
        assert release.wait(3)
        return backend.manager

    backend.factory.side_effect = occupy
    backend.store._client.close.side_effect = closed.set
    health = Mock(return_value={"configuration": "valid"})
    monkeypatch.setattr("memflow.remote_server.service_status", health)
    server = create_server(
        replace(settings, max_backend_workers=1, request_timeout_seconds=0.1)
    )
    with TestClient(
        server.streamable_http_app(), base_url="http://localhost"
    ) as client:
        try:
            first = http_tool(client, "read_skill", {"skill_id": backend.record.id})
            assert first["isError"] and "unavailable" in first["content"][0]["text"]
            assert backend.factory.call_count == 1
            for name, arguments in (
                ("read_skill", {"skill_id": backend.record.id}),
                ("list_skills", {}),
            ):
                result = http_tool(client, name, arguments)
                assert result["isError"]
                assert "busy; retry later" in result["content"][0]["text"]
                assert "unavailable" not in result["content"][0]["text"]
            status = http_tool(client, "status")
            assert not status["isError"]
            assert status["structuredContent"] == {
                "configuration": "valid",
                "state": "busy",
                "message": "MemFlow service is busy; retry later.",
            }
            retrieved = http_tool(client, "retrieve_context", {"prompt": "task"})
            assert not retrieved["isError"]
            assert json.loads(retrieved["content"][0]["text"]) == {"hook_output": {}}
            download = client.get("/bundles", params={"skill_id": backend.record.id})
            assert download.status_code == 503
            assert download.json() == {
                "code": "busy",
                "error": "MemFlow service is busy; retry later.",
            }
            assert backend.factory.call_count == 1
            health.assert_not_called()
        finally:
            release.set()
            assert closed.wait(2)
        recovered = http_tool(client, "read_skill", {"skill_id": backend.record.id})
        assert not recovered["isError"]
        assert recovered["structuredContent"]["status"] == "requires_local_restore"


@pytest.mark.parametrize("failure", [RuntimeError, TimeoutError])
def test_backend_failures_remain_unavailable(settings, backend, monkeypatch, failure):
    backend.factory.side_effect = failure("private backend details")
    monkeypatch.setattr(
        "memflow.remote_server.service_status",
        Mock(side_effect=failure("private backend details")),
    )
    server = create_server(settings)
    with TestClient(
        server.streamable_http_app(), base_url="http://localhost"
    ) as client:
        for name, arguments in (
            ("read_skill", {"skill_id": backend.record.id}),
            ("list_skills", {}),
        ):
            result = http_tool(client, name, arguments)
            assert result["isError"]
            assert "unavailable" in result["content"][0]["text"]
            assert "private" not in result["content"][0]["text"]
        status = http_tool(client, "status")
        assert status["structuredContent"] == {
            "configuration": "valid",
            "state": "unavailable",
        }
        retrieved = http_tool(client, "retrieve_context", {"prompt": "task"})
        assert json.loads(retrieved["content"][0]["text"]) == {"hook_output": {}}
        download = client.get("/bundles", params={"skill_id": backend.record.id})
        assert download.status_code == 503
        assert download.json() == {"error": "MemFlow skill store is unavailable."}


def test_central_config_is_explicit_and_validated(tmp_path, settings, monkeypatch):
    monkeypatch.setenv("QDRANT_BASE_URL", "http://unrelated")
    path = tmp_path / "config.json"
    values = {
        "backend": {
            "qdrant_url": "http://localhost:6333",
            "embedding_base_url": "http://localhost:8001/v1",
            "embedding_model": "test",
            "embedding_dimensions": 3,
        },
        "retrieval": {"top_k": 1},
        "retrieval_timeout_seconds": 0.5,
        "max_backend_workers": 2,
    }
    path.write_text(json.dumps(values))
    parsed = RemoteSettings.from_file(path)
    assert parsed.backend == settings.backend
    assert parsed.max_backend_workers == 2
    for mode in ("dense", "hybrid", "invalid"):
        path.write_text(
            json.dumps(
                {**values, "backend": {**values["backend"], "search_mode": mode}}
            )
        )
        if mode == "invalid":
            with pytest.raises(ConfigurationError):
                RemoteSettings.from_file(path)
        else:
            assert RemoteSettings.from_file(path).backend.search_mode == mode
    assert parsed.catalog_config()["retrieval"]["candidate_k"] == 20
    for key, bad in [
        ("retrieval", {"user_id": "default"}),
        ("request_timeout_seconds", False),
        ("port", 0),
        ("max_backend_workers", 0),
        ("max_backend_workers", True),
        ("max_backend_workers", 1.5),
    ]:
        path.write_text(json.dumps({**values, key: bad}))
        with pytest.raises(ConfigurationError):
            RemoteSettings.from_file(path)


@pytest.mark.parametrize("scores", [False, True])
def test_score_metadata_matches_render_budget(settings, backend, scores):
    server = create_server(settings)
    result = json.loads(
        call(server, "retrieve_context", {"prompt": "task", "include_scores": scores})[
            0
        ].text
    )
    assert ("skills" in result) is scores
    if scores:
        assert result["skills"] == [
            {"id": backend.record.id, "name": "commit-craft", "rank": 1, "score": 0.9}
        ]
    tiny = create_server(
        replace(settings, rendering={**settings.rendering, "max_chars": 1})
    )
    empty = json.loads(
        call(tiny, "retrieve_context", {"prompt": "task", "include_scores": scores})[
            0
        ].text
    )
    assert empty == {"hook_output": {}, **({"skills": []} if scores else {})}


@pytest.mark.parametrize("scores", [False, True])
def test_helper_transport_initializes_and_calls_once_without_listing(
    settings, backend, monkeypatch, scores
):
    import httpx

    from memflow.remote_client import _retrieve_response, validate_catalog_response

    server = create_server(settings)
    app = server.streamable_http_app()
    trace = []

    async def traced(scope, receive, send):
        async def incoming():
            message = await receive()
            if message.get("body") and scope.get("method") == "POST":
                trace.append(json.loads(message["body"]))
            return message

        await app(scope, incoming, send)

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: original(transport=httpx.ASGITransport(app=traced), **kw),
    )

    async def scenario():
        async with server.session_manager.run():
            return await _retrieve_response(
                "http://localhost", "task", "/client", scores
            )

    result = asyncio.run(scenario())
    output, metadata, score_kind = validate_catalog_response(result, scores)
    assert score_kind == "dense_cosine_similarity"
    assert "commit-craft" in output["hookSpecificOutput"]["additionalContext"]
    assert (metadata is not None) is scores
    assert [row["method"] for row in trace] == [
        "initialize",
        "notifications/initialized",
        "tools/call",
    ]
    assert trace[-1]["params"]["arguments"] == {
        "prompt": "task",
        "cwd": "/client",
        "include_scores": scores,
    }
