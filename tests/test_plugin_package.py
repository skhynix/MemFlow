# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Plugin metadata and explicit management invocation contracts."""

import json
import re
from pathlib import Path

import yaml

from memflow.embedding_limits import DEFAULT_EMBEDDING_MAX_TOKENS
from memflow.plugin_project import READ_SKILL_TOOL_NAME

ROOT = Path(__file__).resolve().parents[1]


def test_plugin_names_versions_and_default_components():
    plugin = json.loads((ROOT / ".claude-plugin/plugin.json").read_text())
    market = json.loads((ROOT / ".claude-plugin/marketplace.json").read_text())
    version = re.search(
        r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M
    ).group(1)
    assert market["name"] == "memflow-plugins"
    assert market["plugins"][0]["source"] == "./"
    assert plugin["name"] == market["plugins"][0]["name"] == "memflow"
    assert plugin["version"] == market["plugins"][0]["version"] == version
    assert not {"skills", "hooks"} & plugin.keys()
    assert plugin["mcpServers"] == "./mcp.json"
    assert not (ROOT / ".mcp.json").exists()
    for key in ("qdrant_api_key", "embedding_api_key"):
        field = plugin["userConfig"][key]
        assert field["sensitive"] is True
        assert field["required"] is False
        assert field["default"] == ""
    installer = plugin["userConfig"]["install_system_certs"]
    assert installer["type"] == "boolean"
    assert installer["default"] is False
    assert not installer.get("sensitive", False)
    embedding_limit = plugin["userConfig"]["embedding_max_tokens"]
    assert embedding_limit["type"] == "number"
    assert embedding_limit["required"] is False
    assert embedding_limit["default"] == DEFAULT_EMBEDDING_MAX_TOKENS == 32768
    assert embedding_limit["min"] == 1


def test_management_skills_require_explicit_invocation_without_tool_approvals():
    for name in ("add", "sync", "list", "status", "catalog"):
        text = (ROOT / "skills" / name / "SKILL.md").read_text()
        frontmatter = yaml.safe_load(text.split("---", 2)[1])
        assert frontmatter["name"] == name
        assert frontmatter["disable-model-invocation"] is True
        assert frontmatter["user-invocable"] is True
        assert "allowed-tools" not in frontmatter
        config_refs = re.findall(r"\$\{user_config\.([^}]+)\}", text)
        assert config_refs == (["install_system_certs"] if name == "status" else [])


def test_every_mcp_option_is_explicitly_mapped_without_shell_expansion():
    plugin = json.loads((ROOT / ".claude-plugin/plugin.json").read_text())
    servers = json.loads((ROOT / plugin["mcpServers"]).read_text())["mcpServers"]
    assert set(servers) == {"memflow"}
    server = servers["memflow"]
    assert server["command"] == "sh"
    assert server["args"][:3] == [
        "${CLAUDE_PLUGIN_ROOT}/scripts/plugin-runtime.sh",
        "mcp",
        "--prepare",
    ]
    assert server["env"] == {
        "MEMFLOW_PLUGIN_" + name.upper(): "${user_config." + name + "}"
        for name in plugin["userConfig"]
    }
    assert all("user_config" not in arg for arg in server["args"])


def test_hook_registration_uses_runtime_variables_and_exact_read_matchers():
    hooks = json.loads((ROOT / "hooks/hooks.json").read_text())["hooks"]
    assert set(hooks) == {
        "UserPromptSubmit",
        "SessionStart",
        "SessionEnd",
        "PostToolUse",
        "PostToolUseFailure",
    }
    for event in ("PostToolUse", "PostToolUseFailure"):
        assert hooks[event][0]["matcher"] == f"^{READ_SKILL_TOOL_NAME}$"
    for entries in hooks.values():
        for entry in entries:
            for hook in entry["hooks"]:
                assert "${user_config." not in hook["command"]
                assert "${CLAUDE_PLUGIN_ROOT}" not in hook["command"]
                assert (
                    '"$CLAUDE_PLUGIN_ROOT/scripts/plugin-runtime.sh"' in hook["command"]
                )
