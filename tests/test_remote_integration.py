# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in remote flow with isolated Qdrant and a real embedding endpoint.

Set MEMFLOW_TEST_QDRANT_URL and MEMFLOW_TEST_EMBEDDING_{URL,MODEL,DIMENSIONS}.
Only unique test collections are created or removed. No embedding is mocked.
"""

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

import httpx
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from qdrant_client import QdrantClient

from memflow.plugin_config import PluginSettings
from memflow.plugin_services import create_plugin_manager
from memflow.remote_client import READ_SKILL_TOOL, run_hook
from memflow.skills import load_skill

pytestmark = pytest.mark.skipif(
    not all(
        os.environ.get(key)
        for key in (
            "MEMFLOW_TEST_QDRANT_URL",
            "MEMFLOW_TEST_EMBEDDING_URL",
            "MEMFLOW_TEST_EMBEDDING_MODEL",
            "MEMFLOW_TEST_EMBEDDING_DIMENSIONS",
        )
    ),
    reason="requires isolated Qdrant and real embedding endpoint",
)


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_remote_live_retrieval_read_restore_and_no_provisioning(
    tmp_path, monkeypatch, mode
):
    if mode == "hybrid":
        from memflow.plugin_sparse import prepare_model

        prepare_model()
    collection = "remote_flow_" + uuid.uuid4().hex
    missing = "remote_missing_" + uuid.uuid4().hex
    values = {
        "search_mode": mode,
        "qdrant_url": os.environ["MEMFLOW_TEST_QDRANT_URL"],
        "qdrant_collection": collection,
        "embedding_base_url": os.environ["MEMFLOW_TEST_EMBEDDING_URL"],
        "embedding_model": os.environ["MEMFLOW_TEST_EMBEDDING_MODEL"],
        "embedding_dimensions": os.environ["MEMFLOW_TEST_EMBEDDING_DIMENSIONS"],
        "embedding_api_key": os.environ.get("MEMFLOW_TEST_EMBEDDING_API_KEY", ""),
    }
    settings = PluginSettings.from_values(values)
    source = tmp_path / "source"
    source.mkdir()
    (source / "SKILL.md").write_text(
        "---\nname: release-check\ndescription: Check a release using its bundled reference and executable script.\n---\n\n"
        "# REMOTE_BODY_ONLY\nRead reference.txt and execute ./check.sh.\n"
    )
    (source / "reference.txt").write_text("REMOTE_REFERENCE_OK\n")
    (source / "binary").write_bytes(bytes(range(256)))
    (source / ".hidden").write_text("hidden\n")
    (source / "empty").mkdir()
    script = source / "check.sh"
    script.write_text("#!/bin/sh\ncat reference.txt\n")
    script.chmod(0o700)
    record = load_skill(source, user_id="other-member", trust_state="trusted")
    backend = QdrantClient(url=settings.qdrant_url, check_compatibility=False)
    # Only this explicit fixture import provisions the test collection.
    writer = create_plugin_manager(settings, operation="add")
    try:
        writer.store.add(record)
    finally:
        writer.store._client.close()
    source.rename(tmp_path / "source-no-longer-available")
    processes = []
    try:

        def start(config_values):
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            config = tmp_path / f"config-{port}.json"
            config.write_text(
                json.dumps(
                    {
                        "backend": config_values,
                        "port": port,
                        "retrieval_timeout_seconds": 5,
                    }
                )
            )
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "memflow.remote_server",
                    "--config",
                    str(config),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            processes.append(process)
            base = f"http://127.0.0.1:{port}"
            for _ in range(100):
                assert process.poll() is None
                try:
                    httpx.get(base + "/mcp", timeout=0.1)
                    return base
                except httpx.TransportError:
                    time.sleep(0.05)
            raise AssertionError("Remote service did not start")

        base = start(values)
        monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_SERVICE_URL", base)
        owner = "a" * 64
        roots = []

        async def scenario():
            async with streamable_http_client(base + "/mcp") as (read, write, _):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools = await session.list_tools()
                    assert {tool.name for tool in tools.tools} == {
                        "retrieve_context",
                        "read_skill",
                        "list_skills",
                        "status",
                    }
                    catalog = await session.call_tool(
                        "retrieve_context",
                        {
                            "include_scores": True,
                            "prompt": "Check a release using the bundled reference and executable script",
                        },
                    )
                    from memflow.remote_client import validate_catalog_response

                    output, rows, score_kind = validate_catalog_response(catalog, True)
                    assert rows[0]["id"] == record.id
                    if mode == "hybrid":
                        assert rows[0]["score"] == pytest.approx(1.0)
                        assert score_kind == "hybrid_retrieval_score"
                    catalog_text = output["hookSpecificOutput"]["additionalContext"]
                    assert record.id in catalog_text
                    assert "REMOTE_BODY_ONLY" not in catalog_text
                    assert "REMOTE_REFERENCE_OK" not in catalog_text
                    assert "mcp__plugin_memflow_memflow__read_skill" in catalog_text
                    listing = await session.call_tool("list_skills", {})
                    assert record.id in listing.content[0].text
                    assert "REMOTE_BODY_ONLY" not in listing.content[0].text
                    assert "bundle" not in listing.content[0].text
                    for _ in range(2):
                        pending = await session.call_tool(
                            "read_skill", {"skill_id": record.id}
                        )
                        assert not pending.isError
                        assert (
                            pending.structuredContent["status"]
                            == "requires_local_restore"
                        )
                        restored = run_hook(
                            {
                                "hook_event_name": "PostToolUse",
                                "session_id": "live",
                                "tool_name": READ_SKILL_TOOL,
                                "tool_input": {"skill_id": record.id},
                                "tool_response": pending.structuredContent,
                            },
                            tmp_path / "data",
                            owner,
                        )
                        result = json.loads(
                            restored["hookSpecificOutput"]["updatedMCPToolOutput"][0][
                                "text"
                            ]
                        )
                        root = Path(result["skill_root"])
                        roots.append(root)
                        assert result["content"] == record.content
                        assert result["trust_mode"] == "instruction"
                        assert (root / "binary").read_bytes() == bytes(range(256))
                        assert (root / "empty").is_dir() and (
                            root / ".hidden"
                        ).is_file()
                        executed = subprocess.run(
                            [str(root / "check.sh")],
                            cwd=root,
                            capture_output=True,
                            check=True,
                        )
                        assert executed.stdout == b"REMOTE_REFERENCE_OK\n"
                    missing_read = await session.call_tool(
                        "read_skill", {"skill_id": "release-check"}
                    )
                    assert missing_read.isError
                    status = await session.call_tool("status", {})
                    assert status.structuredContent["embedding"]["state"] == "ready"
                    assert status.structuredContent["qdrant"]["state"] == "ready"
            assert roots[0] != roots[1]
            run_hook(
                {
                    "hook_event_name": "SessionEnd",
                    "session_id": "live",
                    "reason": "other",
                },
                tmp_path / "data",
                owner,
            )
            assert all(not root.exists() for root in roots)
            assert backend.count(collection).count == 1
            empty_base = start({**values, "qdrant_collection": missing})
            async with streamable_http_client(empty_base + "/mcp") as (read, write, _):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    for tool, args in [
                        ("retrieve_context", {"prompt": "release"}),
                        ("list_skills", {}),
                        ("status", {}),
                        ("read_skill", {"skill_id": record.id}),
                    ]:
                        await session.call_tool(tool, args)
            assert not backend.collection_exists(missing)

        asyncio.run(scenario())
    finally:
        for process in processes:
            process.terminate()
            process.wait(timeout=10)
        backend.delete_collection(collection)
        backend.close()
