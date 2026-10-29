# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Prompt management uses existing skill semantics and session project paths."""

import asyncio
import io
import json
import subprocess
import sys
import textwrap
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from memflow import MemFlow
from memflow import mcp_server as mcp
from memflow.claude_hook import main as hook_main
from memflow.plugin_project import session_project
from memflow.skills import load_skill
from tests.fakes import FakeSkillStore


@pytest.mark.parametrize("entrypoint", ["mcp", "hook"])
@pytest.mark.parametrize("response_status", [200, 401])
def test_plugin_transport_logs_exclude_connection_values(entrypoint, response_status):
    script = textwrap.dedent(
        """
        import io
        import json
        import logging
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from memflow.plugin_config import PluginSettings
        from memflow.plugin_services import ServiceError, strict_embedding

        # Importing the service adapter alone must preserve SDK logging.
        assert logging.getLogger('httpx').level == logging.NOTSET
        assert logging.getLogger('httpcore').level == logging.NOTSET
        if ENTRYPOINT == 'mcp':
            from memflow import mcp_server
        else:
            from memflow.claude_hook import main
            main(['--print-default-config'], stdout=io.StringIO())
        logging.basicConfig(level=logging.DEBUG, force=True)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                assert self.headers['Authorization'] == 'Bearer private-key-marker'
                self.send_response(RESPONSE_STATUS)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps(
                    {'data': [{'embedding': [1., 2., 3.]}]}
                ).encode())

        endpoint = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        worker = threading.Thread(target=endpoint.serve_forever, daemon=True)
        worker.start()
        settings = PluginSettings.from_values({
            'qdrant_url': 'https://private-qdrant-marker.example',
            'embedding_base_url': (
                f'http://127.0.0.1:{endpoint.server_port}/private-endpoint-marker'
            ),
            'embedding_model': 'private-model-marker',
            'embedding_dimensions': '3',
            'embedding_api_key': 'private-key-marker',
        })
        try:
            try:
                strict_embedding(settings, 'fixed diagnostic')
                print('ready')
            except ServiceError as exc:
                print(exc.code)
        finally:
            endpoint.shutdown()
            endpoint.server_close()
            worker.join()
        """
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            f"ENTRYPOINT = {entrypoint!r}\nRESPONSE_STATUS = {response_status}\n"
            + script,
        ],
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    expected = "ready" if response_status == 200 else "authentication_failed"
    assert result.stdout.strip() == expected
    assert "private-" not in result.stdout + result.stderr
    assert "127.0.0.1" not in result.stdout + result.stderr


@pytest.fixture
def management(monkeypatch, tmp_path):
    store = FakeSkillStore()
    store._client = MagicMock()
    manager = MemFlow(store=store, use_env=False, hybrid_search=False)
    calls = []

    def create(settings, *, operation="read"):
        calls.append(operation)
        return manager

    monkeypatch.setattr(mcp, "create_plugin_manager", create)
    monkeypatch.setattr(
        mcp.PluginSettings,
        "from_environment",
        lambda transport: SimpleNamespace(
            skill_max_bytes=10485760, skill_max_files=1000
        ),
    )
    monkeypatch.setattr(mcp, "_manager", None)
    monkeypatch.setenv("MEMFLOW_PLUGIN_INITIAL_CWD", str(tmp_path))
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)
    skill = tmp_path / "review"
    skill.mkdir()
    (skill / "SKILL.md").write_text(
        "---\nname: review\ndescription: Review code\n---\nReview the patch.\n"
    )
    return manager, calls, skill


def test_add_list_and_sync_preserve_id_user_and_trust(management):
    manager, calls, source = management
    added = mcp.add_skill("review", user_id="author", trust_state="trusted")
    skill_id = added["id"]
    before = manager.store.get(skill_id)
    assert before.source_path == str(source / "SKILL.md")
    assert mcp.list_skills(user_id="different") == []
    assert [s["id"] for s in mcp.list_skills(trust_state="trusted")] == [skill_id]
    (source / "SKILL.md").write_text(
        "---\nname: review\ndescription: Review code\n---\nNew body.\n"
    )
    synced = mcp.sync_skill("review")
    assert synced["id"] == skill_id
    assert synced["governance"]["trust_state"] == "trusted"
    assert manager.store.get(skill_id).user_id == "author"
    assert manager.store.get(skill_id).created_at == before.created_at
    assert calls == ["add", "read", "sync"]


def test_add_keeps_default_untrusted_semantics(management):
    added = mcp.add_skill("review")
    assert added["governance"]["trust_state"] != "trusted"
    assert added["governance"]["mode"] == "data"


@pytest.mark.parametrize("target", ["sdk-assigned-id", "review"])
def test_sync_preserves_sdk_assigned_id(management, target):
    manager, calls, source = management
    record = load_skill(source, user_id="author", source="local", trust_state="trusted")
    record.id = "sdk-assigned-id"
    manager.add(record)
    (source / "SKILL.md").write_text(
        "---\nname: review\ndescription: Review code\n---\nUpdated body.\n"
    )

    synced = mcp.sync_skill(target)

    assert synced["id"] == record.id
    assert [stored.id for stored in manager.store.list()] == [record.id]
    refreshed = manager.store.get(record.id)
    assert "Updated body." in refreshed.content
    assert refreshed.user_id == record.user_id
    assert refreshed.source_path == record.source_path
    assert refreshed.metadata["governance"] == record.metadata["governance"]
    assert refreshed.created_at == record.created_at
    assert calls == ["sync"]


def test_sync_missing_record_never_imports(management):
    manager, _, _ = management
    with pytest.raises(ValueError, match="existing skill"):
        mcp.sync_skill("review")
    assert manager.store.list() == []


@pytest.mark.parametrize("target", ["alias", "alias/SKILL.md"])
def test_add_rejects_symlinked_skill_file(management, target):
    manager, calls, source = management
    alias = source.parent / "alias"
    alias.mkdir()
    (alias / "SKILL.md").symlink_to(source / "SKILL.md")
    with pytest.raises(ValueError, match="symlink"):
        mcp.add_skill(target, user_id="author", trust_state="trusted")
    assert calls == []
    assert manager.store.list() == []


def test_sync_missing_source_marks_existing_record_stale(management):
    manager, _, source = management
    added = mcp.add_skill("review")
    (source / "SKILL.md").unlink()
    synced = mcp.sync_skill(added["id"])
    assert synced["status"] == "stale"
    assert manager.store.get(added["id"]).metadata["skill"]["stale"] is True


def test_invalid_source_is_rejected_before_service_mutations(management):
    _, calls, _ = management
    with pytest.raises((ValueError, FileNotFoundError)):
        mcp.add_skill("missing")
    assert calls == []


def test_mutation_tool_annotations_do_not_claim_read_only_or_idempotent():
    tools = {tool.name: tool for tool in asyncio.run(mcp.server.list_tools())}
    for name in ("add_skill", "sync_skill", "catalog_apply", "catalog_restore"):
        assert tools[name].annotations.readOnlyHint is False
        assert tools[name].annotations.destructiveHint is True
        assert tools[name].annotations.idempotentHint is False
        assert "explicit current user request" in tools[name].description
    for name in ("status", "list_skills", "read_skill", "catalog_status"):
        assert tools[name].annotations.readOnlyHint is True


def test_hook_and_mcp_agree_on_project_despite_changed_working_directory(
    tmp_path, monkeypatch
):
    project = tmp_path / "project"
    project.mkdir()
    cache = tmp_path / "plugin-cache"
    cache.mkdir()
    monkeypatch.chdir(cache)
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(project))
    monkeypatch.setenv("MEMFLOW_PLUGIN_INITIAL_CWD", str(project))
    assert session_project(str(cache)) == session_project() == project
    config_path = project / ".memflow/claude-hook.json"
    config_path.parent.mkdir()
    config_path.write_text(
        json.dumps(
            {
                "memflow": {"env_file": "must-not-load.env"},
                "claude": {"native_catalog_mode": "disabled"},
                "logging": {
                    "path": "logs/audit.jsonl",
                    "record_raw_prompt": True,
                    "record_skill_body": True,
                },
            }
        )
    )
    configs = []

    def factory(config):
        configs.append(config)
        return None

    assert (
        hook_main(
            [],
            stdin=io.StringIO(
                json.dumps(
                    {
                        "cwd": str(project),
                        "hook_event_name": "UserPromptSubmit",
                        "session_id": "session",
                        "prompt": "private prompt",
                    }
                )
            ),
            stdout=io.StringIO(),
            manager_factory=factory,
        )
        == 0
    )
    assert configs[0]["memflow"] == {"user_id": "default"}
    assert configs[0]["claude"]["native_catalog_mode"] == "visible"
    log = project / "logs/audit.jsonl"
    assert log.exists()
    assert "private prompt" not in log.read_text()
    assert not list(cache.iterdir())


@pytest.mark.parametrize("section", ["memflow", "claude", "logging"])
@pytest.mark.parametrize(
    "config_name,value",
    [
        (".memflow/claude-hook.json", None),
        (".memflow/claude-hook.json", False),
        (".memflow/claude-hook.json", []),
        ("custom-hook.json", "private-config-marker"),
    ],
)
def test_invalid_config_section_reports_field_and_config_without_values(
    tmp_path, monkeypatch, capsys, config_name, section, value
):
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path))
    config = tmp_path / config_name
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(json.dumps({section: value}))
    before = config.read_bytes()
    factory = MagicMock(return_value=None)
    output = io.StringIO()
    result = hook_main(
        ["--config", config_name],
        stdin=io.StringIO(
            json.dumps(
                {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": "session",
                    "cwd": str(tmp_path),
                    "prompt": "private-prompt-marker",
                }
            )
        ),
        stdout=output,
        manager_factory=factory,
    )
    assert result == 0
    assert output.getvalue() == ""
    factory.assert_not_called()
    warning = capsys.readouterr().err
    assert f"'{section}' must be a JSON object" in warning
    assert str(config) in warning
    assert "private-config-marker" not in warning
    assert "private-prompt-marker" not in warning
    assert config.read_bytes() == before


@pytest.mark.parametrize("path", [None, "", False])
def test_disabled_logging_path_preserves_hook_retrieval(
    tmp_path, monkeypatch, capsys, path
):
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path))
    config = tmp_path / ".memflow/claude-hook.json"
    config.parent.mkdir()
    config.write_text(json.dumps({"logging": {"path": path}}))
    factory = MagicMock(return_value=None)
    assert (
        hook_main(
            [],
            stdin=io.StringIO(
                json.dumps(
                    {
                        "hook_event_name": "UserPromptSubmit",
                        "session_id": "session",
                        "cwd": str(tmp_path),
                        "prompt": "task",
                    }
                )
            ),
            stdout=io.StringIO(),
            manager_factory=factory,
        )
        == 0
    )
    factory.assert_called_once()
    assert capsys.readouterr().err == ""


def test_unknown_project_refuses_mutation_target():
    with pytest.raises(ValueError, match="unknown"):
        session_project(environ={})
    with pytest.raises(ValueError, match="unknown"):
        session_project(environ={"CLAUDE_PROJECT_DIR": "relative"})


def test_catalog_status_does_not_initialize_services(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMFLOW_PLUGIN_INITIAL_CWD", str(tmp_path))
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)
    monkeypatch.setattr(
        mcp, "_get_manager", MagicMock(side_effect=AssertionError("service"))
    )
    monkeypatch.setattr(
        mcp.PluginSettings,
        "from_environment",
        MagicMock(side_effect=AssertionError("settings")),
    )
    assert mcp.catalog_status()["settings_path"] == str(
        tmp_path / ".claude/settings.local.json"
    )
    assert not (tmp_path / ".memflow").exists()


def test_add_reports_request_budget_without_unmasking_backend_errors(
    management, monkeypatch
):
    from memflow.store import RequestSizeError

    manager, _, _ = management

    def reject_budget(record):
        raise RequestSizeError(
            "Serialized Qdrant request is 2000 bytes; exceeds max_request_bytes=1000"
        )

    monkeypatch.setattr(manager.store, "add", reject_budget)
    with pytest.raises(RequestSizeError, match="max_request_bytes=1000"):
        mcp.add_skill("review")

    def reject_backend(record):
        raise ValueError("private backend detail")

    monkeypatch.setattr(manager.store, "add", reject_backend)
    with pytest.raises(RuntimeError, match="^MemFlow skill import failed[.]$"):
        mcp.add_skill("review")


@pytest.mark.parametrize("target", ["review", "review/SKILL.md"])
def test_mcp_path_sync_rejects_skill_link_before_redirecting(management, target):
    manager, _, source = management
    a = mcp.add_skill("review")
    other = source.parent / "other"
    other.mkdir()
    (other / "SKILL.md").write_text("# Other")
    (other / "data").write_text("old")
    b = mcp.add_skill("other")
    before = [manager.store.get(item["id"]) for item in (a, b)]
    (source / "SKILL.md").unlink()
    (source / "SKILL.md").symlink_to(other / "SKILL.md")
    (other / "data").write_text("new")
    with pytest.raises(ValueError, match="symlink"):
        mcp.sync_skill(target)
    assert [manager.store.get(item["id"]) for item in (a, b)] == before
