# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in HTTP Qdrant and real stdio MCP checks; never use an existing collection.

Run with MEMFLOW_TEST_QDRANT_URL pointing to an isolated disposable server.
The embedding fixture supplies deterministic vectors, not model quality evidence.
"""

import asyncio
import json
import os
import subprocess
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from qdrant_client import QdrantClient, models

from memflow.skills import load_skill
from memflow.store import QdrantStore

URL = os.environ.get("MEMFLOW_TEST_QDRANT_URL")
pytestmark = pytest.mark.skipif(not URL, reason="requires isolated HTTP Qdrant")


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_stdio_bundle_delivery_and_source_independence(tmp_path, monkeypatch, mode):
    from memflow.claude_hook import run_hook
    from memflow.mcp_server import sync_skill
    from memflow.plugin_config import PluginSettings
    from memflow.plugin_sparse import prepare_model
    from memflow.remote_server import RemoteSettings, create_server

    if mode == "hybrid":
        prepare_model()
    source = tmp_path / "source"
    source.mkdir()
    original_markdown = (
        b"# Fixture\r\nRead .hidden; run ./run.sh from skill_root.\r\nNUL: \x00\r\n"
    )
    (source / "SKILL.md").write_bytes(original_markdown)
    (source / ".hidden").write_bytes(b"relative dependency\n")
    (source / "binary").write_bytes(bytes(range(256)))
    (source / "empty").mkdir()
    (source / "run.sh").write_bytes(b"#!/bin/sh\ncat .hidden\n")
    (source / "run.sh").chmod(0o755)
    collection = "optional_files_" + uuid.uuid4().hex
    embedded = []

    class Embeddings(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            embedded.append(request["input"])
            # Orthogonal queries separate the dense threshold from top-relative fusion.
            vector = (
                [0, 0, 1] if request["input"] in ("unrelated", "the") else [1, 0.5, 0]
            )
            body = json.dumps({"data": [{"embedding": vector}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Embeddings)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    env = {
        **os.environ,
        "MEMFLOW_PLUGIN_INITIAL_CWD": str(tmp_path),
        "CLAUDE_PROJECT_DIR": str(tmp_path),
        "MEMFLOW_PLUGIN_QDRANT_URL": URL,
        "MEMFLOW_PLUGIN_SEARCH_MODE": mode,
        "MEMFLOW_PLUGIN_QDRANT_COLLECTION": collection,
        "MEMFLOW_PLUGIN_EMBEDDING_BASE_URL": f"http://127.0.0.1:{http.server_port}/v1",
        "MEMFLOW_PLUGIN_EMBEDDING_MODEL": "fixture",
        "MEMFLOW_PLUGIN_EMBEDDING_DIMENSIONS": "3",
        "MEMFLOW_PLUGIN_SKILL_MAX_BYTES": "2048",
        "MEMFLOW_PLUGIN_SKILL_MAX_FILES": "4",
        "MEMFLOW_PLUGIN_QDRANT_MAX_REQUEST_BYTES": "16384",
    }
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "memflow.mcp_server"], env=env
    )
    roots = []

    async def scenario():
        async with stdio_client(params) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                await session.initialize()

                async def call(name, arguments):
                    result = await session.call_tool(name, arguments)
                    assert not result.isError, result
                    return result.structuredContent

                added = await call("add_skill", {"path": str(source)})
                skill_id = added["id"]
                for _ in range(2):
                    response = await call("read_skill", {"skill_id": skill_id})
                    roots.append(Path(response["skill_root"]))
                    assert (
                        response["content"].encode()
                        == (roots[-1] / "SKILL.md").read_bytes()
                        == original_markdown
                    )
                    assert (roots[-1] / "binary").read_bytes() == bytes(range(256))
                    assert (roots[-1] / "empty").is_dir()
                assert roots[0] != roots[1]
                execution = subprocess.run(
                    [str(roots[0] / "run.sh")],
                    cwd=roots[0],
                    capture_output=True,
                    check=True,
                )
                assert execution.stdout == b"relative dependency\n"
                # Verify actual MCP-process settings: a fifth file must be rejected.
                (source / "over-limit").touch()
                rejected = await session.call_tool("add_skill", {"path": str(source)})
                assert rejected.isError
                (source / "over-limit").unlink()
                if mode == "hybrid":
                    before = client.scroll(collection, with_vectors=True)[0][0].vector
                    assert set(before) == {"dense", "sparse"}
                    # Same collection, a second client selecting dense retrieval.
                    for key, value in env.items():
                        if key.startswith("MEMFLOW_PLUGIN_"):
                            monkeypatch.setenv(key, value)
                    monkeypatch.setenv("MEMFLOW_PLUGIN_SEARCH_MODE", "dense")
                    (source / "SKILL.md").write_bytes(original_markdown + b"Zirconium")
                    assert sync_skill(skill_id)["event"] == "SYNC_SKILL"
                    after = client.scroll(collection, with_vectors=True)[0][0].vector
                    assert after["dense"] == before["dense"]
                    assert after["sparse"].indices != before["sparse"].indices
                (source / ".hidden").write_bytes(b"updated dependency\n")
                updated_markdown = original_markdown + b"Updated: \x00\r\n"
                (source / "SKILL.md").write_bytes(updated_markdown)
                assert (await call("sync_skill", {"path_or_id": skill_id}))[
                    "event"
                ] == "SYNC_SKILL"
                source.rename(tmp_path / "moved-source")
                assert (await call("sync_skill", {"path_or_id": skill_id}))[
                    "status"
                ] == "stale"
                latest = await call("read_skill", {"skill_id": skill_id})
                roots.append(Path(latest["skill_root"]))
                assert (
                    latest["content"].encode()
                    == (roots[-1] / "SKILL.md").read_bytes()
                    == updated_markdown
                )
                assert (roots[0] / "SKILL.md").read_bytes() == original_markdown
                assert (roots[-1] / ".hidden").read_bytes() == b"updated dependency\n"
                assert (roots[0] / ".hidden").read_bytes() == b"relative dependency\n"
                assert (await call("list_skills", {})) is not None

    client = QdrantClient(url=URL, check_compatibility=False)
    try:
        asyncio.run(scenario())
        for key, value in env.items():
            if key.startswith("MEMFLOW_PLUGIN_"):
                monkeypatch.setenv(
                    key.replace("MEMFLOW_PLUGIN_", "CLAUDE_PLUGIN_OPTION_"), value
                )
        hook_config = tmp_path / "hook.json"
        hook_config.write_text(
            json.dumps(
                {
                    "retrieval": {
                        "top_k": 1,
                        "candidate_k": 2,
                        "min_score": 0.8,
                        "include_cwd_in_query": False,
                    }
                }
            )
        )
        payload = {
            "hook_event_name": "UserPromptSubmit",
            "prompt": "Find the fixture",
            "cwd": str(tmp_path),
            "session_id": "integration",
        }
        remote = create_server(
            RemoteSettings(
                backend=PluginSettings.from_environment("hook"),
                retrieval=json.loads(hook_config.read_text())["retrieval"],
            )
        )
        for prompt, included in (
            ("Find the fixture", True),
            ("unrelated", mode == "hybrid"),
            ("the", False),
        ):
            output = run_hook(
                json.dumps({**payload, "prompt": prompt}),
                project_root=tmp_path,
                config_path=hook_config,
            )
            assert ("<retrieved_skills>" in output) == included
            response = asyncio.run(
                remote.call_tool(
                    "retrieve_context", {"prompt": prompt, "include_scores": True}
                )
            )
            envelope = json.loads(response[0].text)
            assert bool(envelope["hook_output"]) == included
            assert len(envelope["skills"]) == int(included)
        assert roots and all(not root.exists() for root in roots)
        assert all(
            "relative dependency" not in text
            and "updated dependency" not in text
            and "\x00" not in text
            for text in embedded
        )
        assert client.count(collection).count == 1
    finally:
        if client.collection_exists(collection):
            client.delete_collection(collection)
        client.close()
        http.shutdown()
        http.server_close()
        thread.join()


def test_real_qdrant_discovery_projections_and_replacement(tmp_path, monkeypatch):
    (tmp_path / "SKILL.md").write_text("# Skill")
    (tmp_path / "resource").write_bytes(b"AUXILIARY_ONLY_MARKER")
    record = load_skill(tmp_path)
    collection = "optional_projection_" + uuid.uuid4().hex
    monkeypatch.setattr(QdrantStore, "_compute_emb", lambda *a, **kw: [1.0, 0.5, 0.0])
    sparse = models.SparseVector(indices=[1], values=[1.0])
    monkeypatch.setattr(QdrantStore, "_compute_sparse", lambda *a, **kw: sparse)
    store = QdrantStore(
        base_url=URL,
        collection_name=collection,
        emb_api_base="http://unused",
        emb_dim=3,
        create_with_sparse=True,
    )
    try:
        store.add(record)
        assert store.get(record.id).bundle == record.bundle
        for mode in ("dense", "sparse", "hybrid"):
            found = store.search_hybrid("query", mode=mode)
            assert found and all(
                not r.skill.bundle_loaded and r.skill.bundle is None for r in found
            )
        assert all(not r.bundle_loaded and r.bundle is None for r in store.list())
        assert not store.search("query")[0].skill.bundle_loaded
        monkeypatch.setattr(store, "_compute_sparse", lambda *a, **kw: None)
        assert not store.search_hybrid("query")[0].skill.bundle_loaded
        (tmp_path / "resource").write_bytes(b"replacement")
        replacement = load_skill(tmp_path)
        store.add(replacement)
        assert store.get(record.id).bundle == replacement.bundle

        # A stale marker must not re-upsert the snapshot read before another
        # writer publishes a newer bundle, content, vector, or trust state.
        from memflow.manager import MemFlow

        (tmp_path / "SKILL.md").write_text("# Concurrent revision")
        (tmp_path / "resource").write_bytes(b"concurrent bytes")
        latest = load_skill(tmp_path)
        latest.id = record.id
        latest.metadata["governance"]["trust_state"] = "blocked"
        latest.metadata["skill"]["concurrent_field"] = "keep"
        latest.metadata["other"] = {"keep": True}
        (tmp_path / "SKILL.md").unlink()
        get = store.get
        pending = True
        stored_vectors = []

        def get_then_replace(skill_id):
            nonlocal pending
            snapshot = get(skill_id)
            if pending:
                pending = False
                store.add(latest)
                points, _ = store._client.scroll(collection, limit=1, with_vectors=True)
                stored_vectors.append(points[0].vector)
            return snapshot

        monkeypatch.setattr(store, "get", get_then_replace)
        assert MemFlow(store=store, use_env=False).sync_skill(record.id)["status"] == (
            "stale"
        )
        current = get(record.id)
        assert current.bundle == latest.bundle
        assert current.content == latest.content
        assert current.metadata["governance"]["trust_state"] == "blocked"
        assert current.metadata["skill"]["concurrent_field"] == "keep"
        assert current.metadata["other"] == {"keep": True}
        assert current.metadata["skill"]["stale"] is True
        points, _ = store._client.scroll(collection, limit=1, with_vectors=True)
        assert points[0].vector == stored_vectors[0]
    finally:
        store._client.delete_collection(collection)
        store._client.close()
