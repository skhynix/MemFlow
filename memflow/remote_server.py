# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Read-only, centrally configured Streamable HTTP MCP service."""

from __future__ import annotations

import argparse
import json
import math
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlencode

import anyio
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from starlette.responses import JSONResponse

from memflow.bundles import validate_bundle
from memflow.debug_log import rendered_metadata
from memflow.plugin_config import ConfigurationError, PluginSettings
from memflow.plugin_services import (
    configure_plugin_logging,
    create_plugin_manager,
    service_status,
)
from memflow.plugin_sparse import prepare_model
from memflow.skill_context import (
    CatalogRenderer,
    SkillContextRequest,
    SkillContextSelector,
)
from memflow.skill_read import lookup_skill, skill_read_metadata


@dataclass(frozen=True)
class RemoteSettings:
    backend: PluginSettings
    host: str = "127.0.0.1"
    port: int = 8000
    allowed_hosts: tuple[str, ...] = (
        "127.0.0.1",
        "127.0.0.1:*",
        "localhost",
        "localhost:*",
        "[::1]",
        "[::1]:*",
    )
    allowed_origins: tuple[str, ...] = (
        "http://127.0.0.1:*",
        "http://localhost:*",
        "http://[::1]:*",
    )
    request_timeout_seconds: float = 10.0
    retrieval_timeout_seconds: float = 2.0
    max_backend_workers: int = 40
    retrieval: dict[str, Any] = field(
        default_factory=lambda: {
            "top_k": 3,
            "candidate_k": 20,
            "min_score": 0.2,
            "include_cwd_in_query": True,
        }
    )
    rendering: dict[str, Any] = field(
        default_factory=lambda: {
            "max_chars": 6000,
            "hard_max_chars": 10000,
            "max_chars_per_skill": 3000,
        }
    )

    @classmethod
    def from_file(cls, path: Path) -> RemoteSettings:
        try:
            values = json.loads(path.read_text())
            if not isinstance(values, dict) or set(values) - set(
                cls.__dataclass_fields__
            ):
                raise ValueError
            backend = values.pop("backend")
            if not isinstance(backend, dict) or set(backend) - set(
                PluginSettings.__dataclass_fields__
            ):
                raise ValueError
            # JSON configuration accepts numeric dimensions as well as strings.
            if "embedding_dimensions" in backend:
                backend["embedding_dimensions"] = str(backend["embedding_dimensions"])
            settings = cls(backend=PluginSettings.from_values(backend), **values)
            settings.validate()
            return settings
        except (OSError, ValueError, TypeError, KeyError):
            raise ConfigurationError(
                "Invalid remote service configuration; check the central JSON file."
            ) from None

    def validate(self) -> None:
        if not isinstance(self.host, str) or not self.host.strip():
            raise ValueError("host must be non-empty")
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError("port must be in 1..65535")
        if type(self.max_backend_workers) is not int or self.max_backend_workers <= 0:
            raise ValueError("max_backend_workers must be a positive integer")
        for value in (self.allowed_hosts, self.allowed_origins):
            if (
                not isinstance(value, (list, tuple))
                or not value
                or not all(isinstance(item, str) and item for item in value)
            ):
                raise ValueError("Host and origin allowlists must be non-empty")
        for value in (self.request_timeout_seconds, self.retrieval_timeout_seconds):
            if (
                type(value) not in (float, int)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError("Timeouts must be finite and positive")
        for name, defaults in (
            (
                "retrieval",
                RemoteSettings.__dataclass_fields__["retrieval"].default_factory(),
            ),
            (
                "rendering",
                RemoteSettings.__dataclass_fields__["rendering"].default_factory(),
            ),
        ):
            config = getattr(self, name)
            if not isinstance(config, dict) or set(config) - set(defaults):
                raise ValueError("Unknown retrieval or rendering setting")
            for key, default in defaults.items():
                value = config.get(key, default)
                if type(default) is bool:
                    if type(value) is not bool:
                        raise ValueError("Expected a boolean")
                elif type(default) is int:
                    if type(value) is not int or value <= 0:
                        raise ValueError("Expected a positive integer")
                elif (
                    type(value) not in (int, float)
                    or not math.isfinite(value)
                    or not 0 <= value <= 1
                ):
                    raise ValueError("Expected a score in 0..1")

    def catalog_config(self) -> dict[str, Any]:
        defaults = RemoteSettings(self.backend)
        return {
            "retrieval": {**defaults.retrieval, **self.retrieval},
            "rendering": {**defaults.rendering, **self.rendering},
        }


class _BackendBusy(RuntimeError):
    """All backend capacity is occupied by active service operations."""


async def _bounded(call: Callable, seconds: float, slots: threading.BoundedSemaphore):
    def run():
        # Capacity belongs to the actual backend operation, including client
        # cleanup. A response timeout cannot admit another operation in its place.
        if not slots.acquire(blocking=False):
            raise _BackendBusy("MemFlow service is busy; retry later.")
        try:
            return call()
        finally:
            slots.release()

    with anyio.fail_after(seconds):
        return await anyio.to_thread.run_sync(run, abandon_on_cancel=True)


def create_server(settings: RemoteSettings) -> FastMCP:
    settings.validate()
    configure_plugin_logging()
    prepare_model()
    slots = threading.BoundedSemaphore(settings.max_backend_workers)
    server = FastMCP(
        "memflow",
        host=settings.host,
        port=settings.port,
        stateless_http=True,
        json_response=True,
        transport_security=TransportSecuritySettings(
            allowed_hosts=list(settings.allowed_hosts),
            allowed_origins=list(settings.allowed_origins),
        ),
        instructions=(
            "Select skills from the retrieved catalog and call read_skill by exact ID. "
            "A requires_local_restore response is pending, not a completed read. "
            "Use files only after the local hook returns content and skill_root. "
            "This service does not register skills or modify native catalogs."
        ),
    )
    readonly = ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    )

    @contextmanager
    def manager_scope():
        manager = create_plugin_manager(settings.backend)
        try:
            yield manager
        finally:
            if manager is not None:
                manager.store._client.close()

    def read_record(skill_id: str, *, with_bundle: bool) -> dict[str, Any]:
        with manager_scope() as manager:
            if manager is None:
                raise ValueError(f"skill not found: {skill_id}")
            record = lookup_skill(manager.store, skill_id)
            validate_bundle(record.bundle, record.content)
            if with_bundle:
                return {**skill_read_metadata(record), "bundle": record.bundle}
            return {
                "status": "requires_local_restore",
                "id": record.id,
                "download_path": "bundles?" + urlencode({"skill_id": record.id}),
                "bundle_digest": record.bundle["digest"],
                "message": "Local files are not ready. The MemFlow hook must restore this skill.",
            }

    def retrieve(prompt: str, cwd: str, include_scores: bool) -> dict[str, Any]:
        config = settings.catalog_config()
        with manager_scope() as manager:
            if manager is None:
                return {"hook_output": {}, **({"skills": []} if include_scores else {})}
            request = SkillContextRequest(
                prompt=prompt,
                cwd=cwd,
                agent="claude-code",
                adapter="remote-mcp",
                session_id="",
                transcript_path="",
                user_id=None,
                project_scope="",
            )
            candidates, _ = SkillContextSelector(config).select(manager, request)
            rendered = CatalogRenderer(
                config, read_skill_tool="mcp__plugin_memflow_memflow__read_skill"
            ).render(candidates, trace_id="")
        hook_output = {}
        if rendered.xml:
            hook_output = {
                "hookSpecificOutput": {
                    "hookEventName": "UserPromptSubmit",
                    "additionalContext": rendered.xml,
                }
            }
        result = {"hook_output": hook_output}
        if include_scores:
            rows, score_kind = rendered_metadata(rendered.skills)
            if settings.backend.search_mode == "hybrid":
                for row in rows:
                    row["score_kind"] = score_kind
            result["skills"] = rows
        return result

    @server.tool(annotations=readonly, structured_output=False)
    async def retrieve_context(
        prompt: str, cwd: str = "", include_scores: bool = False
    ) -> str:
        """Render a compact catalog; client cwd is query text, never a local path."""
        try:
            result = await _bounded(
                partial(retrieve, prompt, cwd, include_scores),
                settings.retrieval_timeout_seconds,
                slots,
            )
        except Exception:
            if include_scores:
                raise ToolError("Catalog retrieval failed") from None
            result = {"hook_output": {}}
        # The one-shot helper forwards only hook_output to Claude.
        return json.dumps(result, ensure_ascii=False)

    @server.tool(annotations=readonly, structured_output=True)
    async def read_skill(skill_id: str) -> dict[str, Any]:
        """Request a skill by exact ID. Files are usable only after local restoration."""
        try:
            return await _bounded(
                partial(read_record, skill_id, with_bundle=False),
                settings.request_timeout_seconds,
                slots,
            )
        except (ValueError, PermissionError, _BackendBusy):
            raise
        except Exception:
            raise RuntimeError("MemFlow skill store is unavailable") from None

    @server.custom_route("/bundles", methods=["GET"])
    async def download(request):
        # Apply the MCP SDK's host/origin checks to the companion HTTP route too.
        from mcp.server.transport_security import TransportSecurityMiddleware

        error = await TransportSecurityMiddleware(
            server.settings.transport_security
        ).validate_request(request)
        if error is not None:
            return error
        skill_id = request.query_params.get("skill_id", "")
        try:
            result = await _bounded(
                partial(read_record, skill_id, with_bundle=True),
                settings.request_timeout_seconds,
                slots,
            )
            return JSONResponse(result, headers={"Cache-Control": "no-store"})
        except _BackendBusy as exc:
            return JSONResponse({"error": str(exc), "code": "busy"}, status_code=503)
        except PermissionError:
            return JSONResponse({"error": "Skill is blocked."}, status_code=403)
        except ValueError:
            return JSONResponse(
                {"error": "Skill is missing or has no valid bundle."}, status_code=404
            )
        except Exception:
            return JSONResponse(
                {"error": "MemFlow skill store is unavailable."}, status_code=503
            )

    def metadata_list() -> list[dict[str, Any]]:
        with manager_scope() as manager:
            if manager is None:
                return []
            return [
                {
                    "id": record.id,
                    "name": skill_read_metadata(record)["name"],
                    "trust_mode": skill_read_metadata(record)["trust_mode"],
                    "governance": record.metadata.get("governance", {}),
                }
                for record in manager.list_skills(user_id=None)
            ]

    @server.tool(annotations=readonly, structured_output=True)
    async def list_skills() -> list[dict[str, Any]]:
        """List shared skill metadata without bodies, bundles, or filesystem paths."""
        try:
            return await _bounded(
                metadata_list, settings.request_timeout_seconds, slots
            )
        except _BackendBusy:
            raise
        except Exception:
            raise RuntimeError("MemFlow skill list is unavailable") from None

    @server.tool(annotations=readonly, structured_output=True)
    async def status() -> dict[str, Any]:
        """Report central backend health; local helper readiness is checked locally."""
        try:
            return await _bounded(
                partial(service_status, settings.backend),
                settings.request_timeout_seconds,
                slots,
            )
        except _BackendBusy as exc:
            return {"configuration": "valid", "state": "busy", "message": str(exc)}
        except Exception:
            return {"configuration": "valid", "state": "unavailable"}

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    try:
        settings = RemoteSettings.from_file(args.config)
    except ConfigurationError as exc:
        parser.error(str(exc))
    create_server(settings).run(transport="streamable-http")


if __name__ == "__main__":
    main()
