# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""One-shot local helper for remote skill restoration and Claude lifecycle."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
import xml.etree.ElementTree as ET
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx

from memflow.claude_hook import RetrievalTimeoutError, retrieval_timeout
from memflow.claude_session_state import ClaudeSessionStateStore
from memflow.debug_log import (
    DENSE_SCORE,
    HYBRID_SCORE,
    Observer,
    diagnostic,
    valid_skills,
)
from memflow.plugin_config import _url
from memflow.skill_files import restore_bundle

READ_SKILL_TOOL = "mcp__plugin_memflow_memflow__read_skill"
RETRIEVAL_SECONDS = 5
DOWNLOAD_SECONDS = 10
RESTORE_SECONDS = 20
CLEANUP_LOCK_SECONDS = 1
MAX_DOWNLOAD_BYTES = 64 * 1024 * 1024


async def _retrieve_response(
    base_url: str, prompt: str, cwd: str, include_scores: bool
):
    import anyio
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    from mcp.types import (
        CallToolRequest,
        CallToolRequestParams,
        CallToolResult,
        ClientRequest,
    )

    # One deadline includes connection, initialization, call and transport exit.
    with anyio.fail_after(RETRIEVAL_SECONDS):
        async with httpx.AsyncClient(
            timeout=RETRIEVAL_SECONDS, follow_redirects=False, trust_env=False
        ) as client:
            async with streamable_http_client(
                base_url + "/mcp", http_client=client
            ) as (read, write, _):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    result = await session.send_request(
                        ClientRequest(
                            CallToolRequest(
                                method="tools/call",
                                params=CallToolRequestParams(
                                    name="retrieve_context",
                                    arguments={
                                        "prompt": prompt,
                                        "cwd": cwd,
                                        "include_scores": include_scores,
                                    },
                                ),
                            )
                        ),
                        CallToolResult,
                    )
    return result


def retrieve_response(base_url: str, prompt: str, cwd: str, include_scores: bool):
    """Bound the whole worker process, including resolver executor shutdown."""
    from mcp.types import CallToolResult

    try:
        result = subprocess.run(
            [sys.executable, "-I", "-m", "memflow.remote_client", "_retrieve"],
            input=json.dumps(
                {
                    "base_url": base_url,
                    "prompt": prompt,
                    "cwd": cwd,
                    "include_scores": include_scores,
                }
            ),
            text=True,
            capture_output=True,
            timeout=RETRIEVAL_SECONDS,
            check=True,
        )
    except subprocess.TimeoutExpired:
        # subprocess.run kills and reaps the worker before raising. No worker
        # result, output or observation can escape after this deadline.
        raise TimeoutError("Catalog retrieval timed out") from None
    return CallToolResult.model_validate_json(result.stdout)


def validate_catalog_response(
    result, include_scores: bool
) -> tuple[dict, list | None, str]:
    if result.isError or len(result.content) != 1 or result.content[0].type != "text":
        raise ValueError("Invalid MCP catalog response")
    envelope = json.loads(result.content[0].text)
    if not isinstance(envelope, dict) or set(envelope) - {"hook_output", "skills"}:
        raise ValueError("Invalid catalog envelope")
    output = envelope.get("hook_output")
    if not isinstance(output, dict):
        raise ValueError("Invalid hook output")
    text = ""
    if output:
        if set(output) != {"hookSpecificOutput"}:
            raise ValueError("Invalid hook output")
        specific = output["hookSpecificOutput"]
        if not isinstance(specific, dict) or set(specific) != {
            "hookEventName",
            "additionalContext",
        }:
            raise ValueError("Invalid hook output")
        if specific["hookEventName"] != "UserPromptSubmit" or not isinstance(
            specific["additionalContext"], str
        ):
            raise ValueError("Invalid hook output")
        text = specific["additionalContext"]
    if not include_scores:
        return output, None, DENSE_SCORE
    rows = envelope.get("skills")
    valid = valid_skills(rows)
    score_kind = DENSE_SCORE
    if valid and rows:
        score_kind = rows[0].get("score_kind", DENSE_SCORE)
        valid = score_kind in (DENSE_SCORE, HYBRID_SCORE) and all(
            row.get("score_kind", DENSE_SCORE) == score_kind for row in rows
        )
    if valid:
        # Metadata must describe precisely the emitted catalog, not candidates.
        try:
            catalog = ET.fromstring(text) if text else None
            valid = catalog is None or catalog.tag == "retrieved_skills"
            entries = catalog.findall("skill") if catalog is not None else []
            valid = valid and [
                (node.findtext("id"), node.findtext("name")) for node in entries
            ] == [(row["id"], row["name"]) for row in rows]
        except ET.ParseError:
            valid = False
    if not valid:
        diagnostic("incomplete catalog metadata")
        rows = None
    else:
        rows = [
            {key: row[key] for key in ("id", "name", "rank", "score")} for row in rows
        ]
    return output, rows, score_kind if valid else DENSE_SCORE


def retrieve_prompt(payload: dict) -> dict:
    observer = Observer(payload, "memflow")
    observer.prompt()
    try:
        base_url = _url(
            {"service_url": os.environ.get("CLAUDE_PLUGIN_OPTION_SERVICE_URL", "")},
            "service_url",
        )
        result = retrieve_response(
            base_url, payload.get("prompt", ""), payload.get("cwd", ""), observer.active
        )
        output, rows, score_kind = validate_catalog_response(result, observer.active)
    except Exception:
        print(
            "MemFlow catalog unavailable; check the service and local helper.",
            file=sys.stderr,
        )
        observer.unavailable(reason="retrieval_failed")
        return {}
    text = output.get("hookSpecificOutput", {}).get("additionalContext", "")
    observer.catalog(text, rows, score_kind)
    return output


def execution_id() -> str:
    """Identify a host execution independently of conversation IDs and clear.

    Claude Code supplies CLAUDE_PID to command hooks. Include process start
    identity to prevent later PID reuse from adopting a previous execution's
    files. Linux ticks avoid changes from wall-clock corrections.
    """
    pid = os.environ.get("CLAUDE_PID", "")
    if not pid.isdecimal() or int(pid) <= 1:
        raise RuntimeError("Claude execution is unknown; restart Claude Code.")
    if sys.platform == "linux":
        stat = Path(f"/proc/{pid}/stat").read_text()
        started = stat.rsplit(")", 1)[1].split()[19]
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        identity = f"{os.getuid()}:{boot}:{pid}:{started}"
    elif sys.platform == "darwin":
        started = subprocess.check_output(
            ["ps", "-p", pid, "-o", "lstart="],
            text=True,
            timeout=1,
        ).strip()
        if not started:
            raise RuntimeError("Claude execution has ended.")
        identity = f"{os.getuid()}:{pid}:{started}"
    else:
        raise RuntimeError("Unsupported local helper platform.")
    return hashlib.sha256(identity.encode()).hexdigest()


class _ExecutionBusy(TimeoutError):
    """Execution files remained locked until the caller's deadline."""


class ExecutionFiles:
    """Own a private subtree for one execution, never for one conversation."""

    def __init__(self, data: Path, owner: str):
        if not re.fullmatch(r"[0-9a-f]{64}", owner):
            raise ValueError("Invalid execution identity")
        self.owner = owner
        self.parent = data / "remote-executions"
        self.root = self.parent / owner

    @contextmanager
    def locked(self, *, deadline: float):
        self.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Keep lock files stable: unlinking a lock while another hook waits can
        # split the lock across two inodes. Forced-termination reclamation is
        # intentionally outside this lifecycle.
        with (self.parent / f"{self.owner}.lock").open("a") as lock:
            try:
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise _ExecutionBusy("Local restoration is busy")
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        time.sleep(min(0.01, remaining))
            except RetrievalTimeoutError:
                # The overall timer can expire before the next lock poll.
                raise _ExecutionBusy("Local restoration is busy") from None
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def prepare(self) -> None:
        if self.root.is_symlink():
            raise ValueError("Invalid execution directory")
        if not self.root.exists():
            self.root.mkdir(mode=0o700)
            (self.root / "owner.json").write_text(json.dumps({"execution": self.owner}))
        if json.loads((self.root / "owner.json").read_text()) != {
            "execution": self.owner
        }:
            raise ValueError("Invalid execution owner")

    def cleanup(self) -> None:
        with self.locked(deadline=time.monotonic() + CLEANUP_LOCK_SECONDS):
            if self.root.exists():
                self.prepare()
                shutil.rmtree(self.root)


def _pending_result(response: Any) -> dict[str, Any]:
    # Claude versions may forward structuredContent or a text content array.
    # Parse only known MCP envelopes, never arbitrary recursively nested data.
    if isinstance(response, str):
        response = json.loads(response)
    if isinstance(response, dict):
        if response.get("isError"):
            raise ValueError("Remote read failed")
        if isinstance(response.get("structuredContent"), dict):
            response = response["structuredContent"]
        elif "content" in response and isinstance(response["content"], list):
            response = response["content"]
    if isinstance(response, list):
        if (
            len(response) != 1
            or not isinstance(response[0], dict)
            or response[0].get("type") != "text"
        ):
            raise ValueError("Invalid remote read response")
        response = json.loads(response[0]["text"])
    if (
        not isinstance(response, dict)
        or response.get("status") != "requires_local_restore"
    ):
        raise ValueError("Remote read is not pending restoration")
    return response


def download_bundle(base_url: str, skill_id: str) -> dict[str, Any]:
    deadline = time.monotonic() + DOWNLOAD_SECONDS
    result: Future = Future()

    def transfer():
        try:
            result.set_result(_download_bundle(base_url, skill_id, deadline))
        except Exception as exc:
            result.set_exception(exc)

    # This one-shot helper must exit even when DNS or HTTP completion stalls.
    # Only the caller restores files and records history after a successful read.
    threading.Thread(target=transfer, daemon=True).start()
    try:
        return result.result(timeout=max(0, deadline - time.monotonic()))
    except FutureTimeoutError:
        raise TimeoutError("Bundle download timed out") from None


def _download_bundle(base_url: str, skill_id: str, deadline: float) -> dict[str, Any]:
    # Never follow a server-provided absolute URL or a redirect. MCP and bundle
    # delivery use the one configured service origin and path prefix.
    chunks = []
    size = 0
    with httpx.Client(timeout=3, follow_redirects=False, trust_env=False) as client:
        with client.stream(
            "GET", base_url + "/bundles", params={"skill_id": skill_id}
        ) as response:
            response.raise_for_status()
            for chunk in response.iter_bytes():
                size += len(chunk)
                if time.monotonic() >= deadline:
                    raise TimeoutError("Bundle download timed out")
                if size > MAX_DOWNLOAD_BYTES:
                    raise ValueError("Bundle download exceeds the local size limit")
                chunks.append(chunk)
    if time.monotonic() >= deadline:
        raise TimeoutError("Bundle download timed out")
    payload = json.loads(b"".join(chunks))
    if not isinstance(payload, dict):
        raise ValueError("Invalid bundle response")
    return payload


def restore_read(
    payload: dict[str, Any], data: Path, owner: str, *, deadline: float
) -> dict[str, str]:
    tool_input = payload.get("tool_input")
    if (
        not isinstance(tool_input, dict)
        or not isinstance(tool_input.get("skill_id"), str)
        or not tool_input["skill_id"]
    ):
        raise ValueError("Missing requested skill ID")
    skill_id = tool_input["skill_id"]
    pending = _pending_result(payload.get("tool_response"))
    if pending.get("id") != skill_id or pending.get(
        "download_path"
    ) != "bundles?" + urlencode({"skill_id": skill_id}):
        raise ValueError("Remote read identity or download path mismatch")
    digest = pending.get("bundle_digest")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Invalid pending bundle digest")
    base_url = _url(
        {"service_url": os.environ.get("CLAUDE_PLUGIN_OPTION_SERVICE_URL", "")},
        "service_url",
    )
    downloaded = download_bundle(base_url, skill_id)
    if downloaded.get("id") != skill_id:
        raise ValueError("Downloaded skill identity mismatch")
    if downloaded.get("trust_mode") not in {"instruction", "data"}:
        raise ValueError("Invalid stored trust mode")
    if not all(isinstance(downloaded.get(k), str) for k in ("name", "content")):
        raise ValueError("Invalid downloaded skill metadata")
    bundle = downloaded.get("bundle")
    if not isinstance(bundle, dict) or bundle.get("digest") != digest:
        raise ValueError("Stored bundle changed; read the skill again")
    files = ExecutionFiles(data, owner)
    session_id = payload.get("session_id")
    if not isinstance(session_id, str) or not session_id:
        raise ValueError("Missing conversation identity")
    with files.locked(deadline=deadline):
        files.prepare()
        root = files.root / uuid.uuid4().hex
        try:
            restore_bundle(bundle, downloaded["content"], root)
            result = {
                "id": skill_id,
                "name": downloaded["name"],
                "content": downloaded["content"],
                "trust_mode": downloaded["trust_mode"],
                "skill_root": str(root),
                "bundle_digest": digest,
            }
            history = ClaudeSessionStateStore(
                data / "remote-sessions"
            ).record_skill_read(
                session_id,
                skill_id,
                result["name"],
            )
            if not history.succeeded:
                raise RuntimeError("Could not record local restoration")
            return result
        except BaseException:
            if root.exists():
                shutil.rmtree(root)
            raise


def _reminder(state, *, resumed: bool) -> str:
    from memflow.claude_compaction import render_compaction_reminder

    if state is None:
        return ""
    return render_compaction_reminder(
        state.skill_reads,
        tool_name=READ_SKILL_TOOL,
        resumed=resumed,
    )[0]


def run_hook(
    payload: dict[str, Any], data: Path, owner: str | None = None
) -> dict[str, Any]:
    event = payload.get("hook_event_name")
    if event == "UserPromptSubmit":
        return retrieve_prompt(payload)
    if event == "PreToolUse":
        Observer(payload, "memflow").read()
        return {}
    if event == "PostToolUse":
        if payload.get("tool_name") != READ_SKILL_TOOL:
            return {}
        try:
            deadline = time.monotonic() + RESTORE_SECONDS
            with retrieval_timeout(RESTORE_SECONDS * 1000):
                result = restore_read(
                    payload, data, owner or execution_id(), deadline=deadline
                )
        except _ExecutionBusy:
            result = {
                "status": "local_restore_failed",
                "failure_reason": "lock_timeout",
                "message": (
                    "Another local skill restoration is still running; "
                    "no new files are ready. Retry read_skill."
                ),
            }
        except Exception:
            result = {
                "status": "local_restore_failed",
                "message": (
                    "Local skill restoration failed; no new files are ready. "
                    "Use /memflow:status to check the helper and service, then retry read_skill."
                ),
            }
        return {
            "hookSpecificOutput": {
                "hookEventName": "PostToolUse",
                "updatedMCPToolOutput": [
                    {"type": "text", "text": json.dumps(result, ensure_ascii=False)}
                ],
            }
        }
    history = ClaudeSessionStateStore(data / "remote-sessions")
    session = payload.get("session_id", "")
    if event == "SessionEnd":
        reason = payload.get("reason")
        if reason == "clear":
            history.advance_context_generation(
                session, reason="clear", clear_skill_reads=True
            )
        elif reason != "resume":
            ExecutionFiles(data, owner or execution_id()).cleanup()
        return {}
    if event == "SessionStart":
        source = payload.get("source", "")
        if source in {"startup", "clear"}:
            result = history.advance_context_generation(
                session, reason=source, clear_skill_reads=True
            )
        elif source in {"compact", "resume"}:
            result = history.advance_context_generation(session, reason=source)
        else:
            return {}
        reminder = (
            _reminder(result.state, resumed=source == "resume")
            if source in {"compact", "resume"}
            else ""
        )
        if reminder:
            return {
                "hookSpecificOutput": {
                    "hookEventName": "SessionStart",
                    "additionalContext": reminder,
                }
            }
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("hook")
    sub.add_parser("_retrieve")
    catalog = sub.add_parser("catalog")
    catalog.add_argument("mode", choices=("status", "minimize", "disable", "restore"))
    catalog.add_argument("--scope", choices=("repository", "directory"))
    args = parser.parse_args()
    try:
        if args.command == "_retrieve":
            request = json.load(sys.stdin)
            result = asyncio.run(_retrieve_response(**request))
            print(result.model_dump_json())
            return
        if args.command == "catalog":
            from memflow.plugin_catalog import catalog_status, change_catalog
            from memflow.plugin_project import session_project

            project = session_project()
            result = (
                catalog_status(project)
                if args.mode == "status"
                else change_catalog(
                    project,
                    mode=args.mode,
                    scope=args.scope,
                )
            )
        else:
            data = Path(os.environ.get("CLAUDE_PLUGIN_DATA", ""))
            if not data.is_absolute():
                raise ValueError("Missing plugin data directory")
            payload = json.load(sys.stdin)
            if not isinstance(payload, dict):
                raise ValueError("Invalid hook input")
            result = run_hook(payload, data)
        print(json.dumps(result, ensure_ascii=False))
    except Exception:
        print(
            "MemFlow local helper failed; use /memflow:status --repair.",
            file=sys.stderr,
        )
        if args.command != "hook":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
