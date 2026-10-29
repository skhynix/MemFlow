# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Local stdio MCP server for stored MemFlow skills."""

from __future__ import annotations

import atexit
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from memflow.plugin_config import ConfigurationError, PluginSettings
from memflow.plugin_project import session_project, source_path
from memflow.plugin_services import (
    ServiceError,
    configure_plugin_logging,
    create_plugin_manager,
    service_status,
)
from memflow.skill_files import SkillDownloads

if TYPE_CHECKING:
    from memflow.manager import MemFlow
    from memflow.store import BaseStore

SERVER_NAME = "memflow"

_downloads = SkillDownloads()
atexit.register(_downloads.cleanup)


@asynccontextmanager
async def _lifespan(app: FastMCP):
    try:
        yield
    finally:
        _downloads.cleanup()


server = FastMCP(
    SERVER_NAME,
    lifespan=_lifespan,
    instructions=(
        "Read skills selected by the MemFlow Claude Code hook by exact ID. "
        "Management writes require an explicit current user request. Ordinary task "
        "prompts, startup, retrieval, status, and configuration failures must not "
        "trigger add, sync, or native catalog changes."
    ),
)
configure_plugin_logging()

_manager: MemFlow | None = None


def _create_manager() -> MemFlow | None:
    return create_plugin_manager(PluginSettings.from_environment("mcp"))


def _get_manager() -> MemFlow | None:
    global _manager
    if _manager is None:
        _manager = _create_manager()
    return _manager


def read_skill_from_store(store: BaseStore, skill_id: str) -> dict[str, str]:
    """Return one complete, non-blocked skill selected by its exact ID."""
    if not skill_id:
        raise ValueError("skill_id must not be empty")

    try:
        record = store.get(skill_id)
    except Exception:
        raise RuntimeError("MemFlow skill store is unavailable") from None
    if record is None or record.id != skill_id:
        raise ValueError(f"skill not found: {skill_id}")
    if record.kind != "skill":
        raise ValueError(f"record is not a skill: {skill_id}")

    skill = record.metadata.get("skill", {})
    if not isinstance(skill, dict):
        skill = {}
    governance = record.metadata.get("governance", {})
    if not isinstance(governance, dict):
        governance = {}

    trust_state = str(governance.get("trust_state") or "unknown")
    stored_mode = str(governance.get("mode") or "data")
    if trust_state == "blocked" or stored_mode == "blocked":
        raise PermissionError(f"skill is blocked: {skill_id}")

    if record.bundle is None:
        raise ValueError(
            "Skill has no stored file bundle; re-register it from its source."
        )
    root = _downloads.restore(record)
    return {
        "skill_root": str(root),
        "bundle_digest": record.bundle["digest"],
        "id": record.id,
        "name": str(skill.get("name") or record.title),
        "trust_mode": "instruction" if stored_mode == "instruction" else "data",
        "content": record.content,
    }


@server.tool(
    name="read_skill",
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=False,
        openWorldHint=False,
    ),
    structured_output=True,
)
def read_skill(skill_id: str) -> dict[str, str]:
    """Download the latest complete skill to a new local directory on every call.

    Return SKILL.md as content and its local skill_root for relative references.
    Read resources from that root. If a script depends on its working directory,
    run it from skill_root using host tools; save lasting outputs in your project.
    MemFlow does not execute scripts or approve execution. Downloads retain the
    stored trust mode and live until MCP process shutdown, including across clear.
    This tool supports the local stdio host, not remote client filesystem paths.
    """
    try:
        manager = _get_manager()
    except Exception:
        raise RuntimeError("MemFlow skill store is unavailable") from None
    if manager is None:
        raise ValueError(f"skill not found: {skill_id}")
    return read_skill_from_store(manager.store, skill_id)


READ_ONLY = ToolAnnotations(
    readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False
)
WRITE = ToolAnnotations(
    readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False
)


@server.tool(annotations=READ_ONLY, structured_output=True)
def status() -> dict[str, Any]:
    """Check configuration and live services without provisioning or importing."""
    try:
        settings = PluginSettings.from_environment("mcp")
    except ConfigurationError as exc:
        return {"configuration": "invalid", "message": str(exc)}
    return service_status(settings)


@server.tool(annotations=READ_ONLY, structured_output=True)
def list_skills(
    user_id: str | None = None, trust_state: str | None = None
) -> list[dict[str, Any]]:
    """List stored skill metadata, optionally filtered by user and trust state."""
    from memflow.manager import _skill_api_payload

    try:
        manager = _get_manager()
        if manager is None:
            return []
        return [
            _skill_api_payload(record, "LIST_SKILL")
            for record in manager.list_skills(user_id=user_id, trust_state=trust_state)
        ]
    except (ConfigurationError, ServiceError):
        raise
    except Exception:
        raise RuntimeError("MemFlow skill list is unavailable.") from None


@server.tool(annotations=WRITE, structured_output=True)
def add_skill(
    path: str,
    user_id: str = "default",
    source: str = "local",
    trust_state: str | None = None,
) -> dict[str, Any]:
    """Import one local source only on an explicit current user request.

    May create the collection and indexes. Never infer trusted status or invoke
    this operation as a startup, retrieval, status, or error-recovery action.
    """
    from memflow.bundles import BundleLimits
    from memflow.manager import _skill_api_payload
    from memflow.skills import load_skill
    from memflow.store import RequestSizeError

    project = session_project()
    settings = PluginSettings.from_environment("mcp")
    record = load_skill(
        source_path(path, project),
        user_id=user_id,
        source=source,
        trust_state=trust_state,
        limits=BundleLimits(settings.skill_max_bytes, settings.skill_max_files),
    )
    manager = create_plugin_manager(settings, operation="add")
    try:
        manager.store.add(record)
        return _skill_api_payload(record, "ADD_SKILL")
    except (ServiceError, RequestSizeError):
        raise
    except Exception:
        raise RuntimeError("MemFlow skill import failed.") from None
    finally:
        manager.store._client.close()


@server.tool(annotations=WRITE, structured_output=True)
def sync_skill(path_or_id: str) -> dict[str, Any]:
    """Update an existing skill only on an explicit current user request.

    Retain stored user, source, and trust semantics. Never provision a collection
    or indexes, import a missing ID, or run as automatic error recovery.
    """
    from memflow.manager import _skill_source_candidate

    project = session_project()
    manager = create_plugin_manager(
        PluginSettings.from_environment("mcp"), operation="sync"
    )
    try:
        existing = manager.store.get(path_or_id)
        if existing is None:
            path = _skill_source_candidate(source_path(path_or_id, project))
            existing = next(
                (
                    record
                    for record in manager.list_skills()
                    if record.source_path == path
                ),
                None,
            )
        if existing is None:
            raise ValueError("Sync requires an existing skill ID or source path.")
        return manager.sync_skill(existing.id)
    except (ValueError, ServiceError):
        raise
    except Exception:
        raise RuntimeError("MemFlow skill synchronization failed.") from None
    finally:
        manager.store._client.close()


@server.tool(annotations=READ_ONLY, structured_output=True)
def catalog_status() -> dict[str, Any]:
    """Inspect native catalog visibility, shared settings scope, and recovery evidence."""
    from memflow.plugin_catalog import catalog_status as inspect_catalog

    return inspect_catalog(session_project())


@server.tool(annotations=WRITE, structured_output=True)
def catalog_apply(mode: str, scope: str) -> dict[str, Any]:
    """Minimize or disable native skills only on an explicit current user request.

    Require repository scope for shared main/linked-worktree settings or directory
    scope outside Git. Preserve user overrides and retain recovery evidence.
    """
    from memflow.plugin_catalog import change_catalog

    if mode not in {"minimize", "disable"}:
        raise ValueError("Choose minimize or disable explicitly.")
    return change_catalog(session_project(), mode=mode, scope=scope)


@server.tool(annotations=WRITE, structured_output=True)
def catalog_restore(scope: str) -> dict[str, Any]:
    """Restore unchanged owned settings only on an explicit current user request.

    Use the retained per-key journal, including after plugin reinstall. Preserve
    external conflicts and never restore an entire settings snapshot.
    """
    from memflow.plugin_catalog import change_catalog

    return change_catalog(session_project(), mode="restore", scope=scope)


def main() -> None:
    """Run the MemFlow MCP server over stdio."""
    global _manager
    _manager = None
    server.run(transport="stdio")


if __name__ == "__main__":
    main()


__all__ = ["main", "read_skill", "read_skill_from_store", "server"]
