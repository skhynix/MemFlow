# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Plugin metadata and explicit management invocation contracts."""

import json
import re
import shlex
from pathlib import Path

import yaml

from memflow.embedding_limits import DEFAULT_EMBEDDING_MAX_TOKENS
from memflow.plugin_project import READ_SKILL_TOOL_NAME

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "plugins/memflow-local"
MARKET = json.loads((REPO / ".claude-plugin/marketplace.json").read_text())
PLUGINS = {entry["name"]: entry for entry in MARKET["plugins"]}


def test_plugin_names_versions_and_default_components():
    plugin = PLUGINS["memflow-local"]
    version = re.search(
        r'^version = "([^"]+)"', (REPO / "pyproject.toml").read_text(), re.M
    ).group(1)
    assert MARKET["name"] == "memflow-plugins"
    assert set(PLUGINS) == {"memflow", "memflow-local"}
    for name, entry in PLUGINS.items():
        assert entry["version"] == version
        assert entry["source"] == "./"
        assert entry["strict"] is False
        assert entry["mcpServers"] == f"./plugins/{name}/mcp.json"
        assert entry["skills"] == [f"./plugins/{name}/skills"]
        assert isinstance(entry["hooks"], dict)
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
    plugin = PLUGINS["memflow-local"]
    servers = json.loads((REPO / plugin["mcpServers"]).read_text())["mcpServers"]
    assert set(servers) == {"memflow"}
    server = servers["memflow"]
    assert server["command"] == "sh"
    assert server["args"][:5] == [
        "${CLAUDE_PLUGIN_ROOT}/scripts/plugin-runtime.sh",
        "mcp",
        "--profile",
        "local",
        "--prepare",
    ]
    assert server["env"] == {
        "MEMFLOW_PLUGIN_" + name.upper(): "${user_config." + name + "}"
        for name in plugin["userConfig"]
        if name != "debug"
    }
    assert all("user_config" not in arg for arg in server["args"])


def test_hook_registration_uses_runtime_variables_and_exact_read_matchers():
    hooks = PLUGINS["memflow-local"]["hooks"]
    assert set(hooks) == {
        "UserPromptSubmit",
        "SessionStart",
        "SessionEnd",
        "PostToolUse",
        "PostToolUseFailure",
        "PreToolUse",
    }
    for event in ("PreToolUse", "PostToolUse", "PostToolUseFailure"):
        assert hooks[event][0]["matcher"] == f"^{READ_SKILL_TOOL_NAME}$"
    for entries in hooks.values():
        for entry in entries:
            for hook in entry["hooks"]:
                assert "${user_config." not in hook["command"]
                assert "${CLAUDE_PLUGIN_ROOT}" not in hook["command"]
                assert (
                    '"$CLAUDE_PLUGIN_ROOT/scripts/plugin-runtime.sh"' in hook["command"]
                )


def test_remote_plugin_has_only_service_configuration_and_local_controls():
    root = REPO / "plugins/memflow"
    plugin = PLUGINS["memflow"]
    assert plugin["name"] == "memflow"
    assert set(plugin["userConfig"]) == {"service_url", "install_system_certs"}
    servers = json.loads((root / "mcp.json").read_text())["mcpServers"]
    assert servers == {
        "memflow": {"type": "http", "url": "${user_config.service_url}/mcp"}
    }
    assert {path.name for path in (root / "skills").iterdir()} == {
        "list",
        "status",
        "catalog",
    }
    for path in (root / "skills").glob("*/SKILL.md"):
        frontmatter = yaml.safe_load(path.read_text().split("---", 2)[1])
        assert frontmatter["disable-model-invocation"] is True
        assert "allowed-tools" not in frontmatter
    assert (
        "catalog --profile remote --root"
        in (root / "skills/catalog/SKILL.md").read_text()
    )
    assert (
        "mcp__plugin_memflow_memflow__catalog"
        not in (root / "skills/catalog/SKILL.md").read_text()
    )
    hooks = plugin["hooks"]
    search = hooks["UserPromptSubmit"][0]["hooks"][0]
    assert search["type"] == "mcp_tool"
    assert search["server"] == "plugin:memflow:memflow"
    assert search["tool"] == "retrieve_context"
    restore = hooks["PostToolUse"][0]
    assert restore["matcher"] == "^mcp__plugin_memflow_memflow__read_skill$"
    assert restore["hooks"][0]["timeout"] > 20
    assert "--event restore" in restore["hooks"][0]["command"]


def test_common_root_has_no_implicit_components_or_runtime_copies():
    for name in (
        ".claude-plugin/plugin.json",
        ".mcp.json",
        ".lsp.json",
        "hooks/hooks.json",
        "skills",
        "commands",
        "agents",
        "output-styles",
        "settings.json",
    ):
        assert not (REPO / name).exists(), name
    for name in PLUGINS:
        root = REPO / "plugins" / name
        assert not (root / ".claude-plugin/plugin.json").exists()
        assert not (root / "hooks/hooks.json").exists()
        assert not (root / "plugin-profile.txt").exists()
        assert not list(root.rglob("*.py"))
        assert not list(root.rglob("uv.lock"))


def test_each_launcher_caller_selects_its_profile():
    for name, plugin in PLUGINS.items():
        profile = "remote" if name == "memflow" else "local"
        for groups in plugin["hooks"].values():
            for group in groups:
                for hook in group["hooks"]:
                    if hook["type"] == "command":
                        args = shlex.split(hook["command"])
                        assert args[:3] == [
                            "sh",
                            "$CLAUDE_PLUGIN_ROOT/scripts/plugin-runtime.sh",
                            "hook",
                        ]
                        assert args[args.index("--profile") + 1] == profile
        status = (REPO / "plugins" / name / "skills/status/SKILL.md").read_text()
        assert f"diagnose --profile {profile}" in status
        assert f"retaining `--profile {profile}`" in status
    catalog = (REPO / "plugins/memflow/skills/catalog/SKILL.md").read_text()
    assert "catalog --profile remote" in catalog


def test_remote_listing_instructions_match_shared_unfiltered_interface():
    remote = (REPO / "plugins/memflow/skills/list/SKILL.md").read_text()
    local = (REPO / "plugins/memflow-local/skills/list/SKILL.md").read_text()
    assert "without arguments" in remote
    assert "unsupported" in remote
    assert "does not return source paths" in remote
    assert "--user-id" not in remote and "--trust-state" not in remote
    assert "--user-id" in local and "--trust-state" in local
