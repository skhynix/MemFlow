# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the local MemFlow MCP skill server."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import memflow.mcp_server as mcp_server_module
from memflow.bundles import bundle_digest
from memflow.mcp_server import read_skill_from_store, server
from memflow.models import SkillRecord
from tests.fakes import FakeSkillStore


def _skill_record(
    *,
    skill_id: str = "skill:commit-craft",
    kind: str = "skill",
    trust_state: str = "trusted",
    trust_mode: str = "instruction",
) -> SkillRecord:
    record = SkillRecord(
        id=skill_id,
        title="fallback-name",
        kind=kind,
        content="---\nname: commit-craft\n---\n\n# Complete skill\n",
        source_path="/private/source/commit-craft/SKILL.md",
        metadata={
            "skill": {
                "name": "commit-craft",
                "root_path": "/private/source/commit-craft",
                "source_path": "/private/source/commit-craft/SKILL.md",
            },
            "governance": {
                "trust_state": trust_state,
                "mode": trust_mode,
            },
        },
    )

    data = record.content.encode()
    record.bundle = {
        "files": [
            {
                "path": "SKILL.md",
                "data": base64.b64encode(data).decode(),
                "sha256": hashlib.sha256(data).hexdigest(),
                "size": len(data),
                "executable": False,
            }
        ],
        "directories": [],
    }
    record.bundle["digest"] = bundle_digest(record.bundle)
    return record


@pytest.fixture(autouse=True)
def isolated_downloads(monkeypatch):
    from memflow.skill_files import SkillDownloads

    downloads = SkillDownloads()
    monkeypatch.setattr(mcp_server_module, "_downloads", downloads)
    yield downloads
    downloads.cleanup()


def test_read_skill_returns_complete_content_and_minimal_metadata():
    store = FakeSkillStore()
    record = _skill_record()
    store.add(record)

    result = read_skill_from_store(store, record.id)

    assert result == {
        "skill_root": result["skill_root"],
        "bundle_digest": record.bundle["digest"],
        "id": record.id,
        "name": "commit-craft",
        "trust_mode": "instruction",
        "content": record.content,
    }
    assert "/private/source" not in repr(result)
    assert (
        Path(result["skill_root"]) / "SKILL.md"
    ).read_bytes() == record.content.encode()


def test_read_skill_uses_exact_id_lookup_only():
    store = FakeSkillStore()
    store.add(_skill_record())

    with pytest.raises(ValueError, match="skill not found"):
        read_skill_from_store(store, "commit-craft")


def test_read_skill_rejects_non_skill_records():
    store = FakeSkillStore()
    store.records["procedure:one"] = _skill_record(
        skill_id="procedure:one", kind="procedure"
    )

    with pytest.raises(ValueError, match="record is not a skill"):
        read_skill_from_store(store, "procedure:one")


@pytest.mark.parametrize(
    ("trust_state", "trust_mode"),
    [("blocked", "data"), ("unknown", "blocked")],
)
def test_read_skill_rejects_blocked_skills(trust_state, trust_mode):
    store = FakeSkillStore()
    store.add(_skill_record(trust_state=trust_state, trust_mode=trust_mode))

    with pytest.raises(PermissionError, match="skill is blocked"):
        read_skill_from_store(store, "skill:commit-craft")


def test_read_skill_defaults_unrecognized_trust_modes_to_data():
    store = FakeSkillStore()
    store.add(_skill_record(trust_state="unknown", trust_mode="unexpected"))

    result = read_skill_from_store(store, "skill:commit-craft")

    assert result["trust_mode"] == "data"


def test_server_exposes_read_and_explicit_management_tools():
    tools = asyncio.run(server.list_tools())

    assert {tool.name for tool in tools} == {
        "read_skill",
        "status",
        "list_skills",
        "add_skill",
        "sync_skill",
        "catalog_status",
        "catalog_apply",
        "catalog_restore",
    }
    assert tools[0].annotations is not None
    assert tools[0].annotations.readOnlyHint is False
    assert tools[0].annotations.destructiveHint is False
    assert tools[0].annotations.idempotentHint is False
    assert tools[0].annotations.openWorldHint is False


def test_registered_tool_returns_text_and_structured_skill(monkeypatch):
    store = FakeSkillStore()
    record = _skill_record()
    store.add(record)
    monkeypatch.setattr(
        mcp_server_module,
        "_manager",
        SimpleNamespace(store=store),
    )

    content, structured = asyncio.run(
        server.call_tool("read_skill", {"skill_id": record.id})
    )

    expected = {
        "skill_root": structured["skill_root"],
        "bundle_digest": record.bundle["digest"],
        "id": record.id,
        "name": "commit-craft",
        "trust_mode": "instruction",
        "content": record.content,
    }
    assert structured == expected
    assert len(content) == 1
    assert json.loads(content[0].text) == expected


def test_tool_hides_store_initialization_details(monkeypatch):
    def fail_to_create_manager():
        raise RuntimeError("connection failed at secret-host:6333")

    monkeypatch.setattr(mcp_server_module, "_manager", None)
    monkeypatch.setattr(mcp_server_module, "_create_manager", fail_to_create_manager)

    with pytest.raises(RuntimeError, match="^MemFlow skill store is unavailable$"):
        mcp_server_module.read_skill("skill:commit-craft")


@pytest.mark.parametrize("error_type", [RuntimeError, ValueError, TimeoutError])
def test_registered_read_hides_backend_retrieval_details(monkeypatch, error_type):
    from mcp.server.fastmcp.exceptions import ToolError

    class UnavailableStore:
        def get(self, skill_id):
            raise error_type("backend failure at http://private-backend.test:6333")

    monkeypatch.setattr(
        mcp_server_module, "_manager", SimpleNamespace(store=UnavailableStore())
    )
    with pytest.raises(ToolError, match="MemFlow skill store is unavailable") as error:
        asyncio.run(server.call_tool("read_skill", {"skill_id": "skill:example"}))
    assert "private-backend" not in str(error.value)


def test_each_read_uses_latest_bundle_without_changing_prior_paths(tmp_path):
    from memflow.manager import MemFlow

    source = tmp_path / "source"
    source.mkdir()
    (source / "SKILL.md").write_bytes(b"# Resource\r\n")
    (source / "data").write_bytes(b"first")
    (source / "empty").mkdir()
    manager = MemFlow(store=FakeSkillStore(), use_env=False)
    added = manager.add_skill(source)
    one = read_skill_from_store(manager.store, added["id"])
    two = read_skill_from_store(manager.store, added["id"])
    assert one["skill_root"] != two["skill_root"]
    assert one["bundle_digest"] == two["bundle_digest"]
    (Path(one["skill_root"]) / "data").write_bytes(b"local edit")
    (source / "data").write_bytes(b"second")
    manager.sync_skill(added["id"])
    source.rename(tmp_path / "moved")
    three = read_skill_from_store(manager.store, added["id"])
    assert three["bundle_digest"] != one["bundle_digest"]
    assert (Path(three["skill_root"]) / "data").read_bytes() == b"second"
    assert (Path(one["skill_root"]) / "data").read_bytes() == b"local edit"
    assert (Path(two["skill_root"]) / "data").read_bytes() == b"first"
    assert (Path(three["skill_root"]) / "empty").is_dir()


def test_lifespan_cleans_up_successful_downloads():
    store = FakeSkillStore()
    record = _skill_record()
    store.add(record)

    async def run():
        async with mcp_server_module._lifespan(server):
            response = read_skill_from_store(store, record.id)
            root = Path(response["skill_root"])
            assert root.is_dir()
        assert not root.exists()

    asyncio.run(run())


def test_read_without_bundle_fails_without_text_only_fallback():
    record = _skill_record()
    record.bundle = None
    store = FakeSkillStore()
    store.add(record)
    with pytest.raises(ValueError, match="bundle"):
        read_skill_from_store(store, record.id)
