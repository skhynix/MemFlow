# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in local observations. No backend configuration or service initialization."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import stat
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

DENSE_SCORE = "dense_cosine_similarity"
HYBRID_SCORE = "hybrid_retrieval_score"
LOCK_SECONDS = 0.2


def enabled() -> bool:
    return os.environ.get("CLAUDE_PLUGIN_OPTION_DEBUG") == "true"


def diagnostic(reason: str) -> None:
    print(f"MemFlow debug: {reason}.", file=sys.stderr)


def log_root() -> Path:
    state = os.environ.get("XDG_STATE_HOME", "")
    base = (
        Path(state)
        if state and Path(state).is_absolute()
        else Path.home() / ".local/state"
    )
    return base / "memflow/debug"


def source_identity(plugin: str) -> str | None:
    """Hash only endpoint and collection identity, never credentials."""
    remote = plugin == "memflow"
    value = os.environ.get(
        "CLAUDE_PLUGIN_OPTION_SERVICE_URL"
        if remote
        else "CLAUDE_PLUGIN_OPTION_QDRANT_URL",
        "",
    ).strip()
    try:
        url = urlsplit(value)
        if url.scheme not in {"http", "https"} or not url.hostname:
            return None
        host = url.hostname.lower()
        if ":" in host:
            host = f"[{host}]"
        port = url.port
        if port and port != (443 if url.scheme == "https" else 80):
            host += f":{port}"
        endpoint = urlunsplit((url.scheme, host, url.path.rstrip("/"), "", ""))
        collection = (
            ""
            if remote
            else os.environ.get(
                "CLAUDE_PLUGIN_OPTION_QDRANT_COLLECTION", "memflow_skills"
            )
        )
        if not remote and not collection:
            return None
        return hashlib.sha256(json.dumps([endpoint, collection]).encode()).hexdigest()
    except (ValueError, TypeError):
        return None


def _open_directory(path: Path) -> int:
    """Walk with directory descriptors so no path component can redirect writes."""
    fd = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for index, part in enumerate(path.parts[1:], 1):
            try:
                os.mkdir(part, mode=0o700, dir_fd=fd)
            except FileExistsError:
                pass
            child = os.open(
                part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd
            )
            os.close(fd)
            fd = child
            if index >= len(path.parts) - 2:
                info = os.fstat(fd)
                if info.st_uid != os.getuid():
                    raise ValueError("Unsafe debug directory")
                os.fchmod(fd, 0o700)
        return fd
    except BaseException:
        os.close(fd)
        raise


def append(record: dict) -> None:
    """Append under a bounded file lock; failures never escape into hook behavior."""
    try:
        session = record["session_id"]
        if not isinstance(session, str) or not session:
            diagnostic("missing session ID; observation skipped")
            return
        encoded = (
            json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
        ).encode("utf-8")
        name = hashlib.sha256(session.encode()).hexdigest() + ".jsonl"
        directory = _open_directory(log_root())
        try:
            fd = os.open(
                name,
                os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK,
                0o600,
                dir_fd=directory,
            )
        finally:
            os.close(directory)
        try:
            info = os.fstat(fd)
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or info.st_uid != os.getuid()
            ):
                raise ValueError("Unsafe debug file")
            os.fchmod(fd, 0o600)
            deadline = time.monotonic() + LOCK_SECONDS
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError
                    time.sleep(0.01)
            size = os.lseek(fd, 0, os.SEEK_END)
            if size and os.pread(fd, 1, size - 1) != b"\n":
                os.write(fd, b"\n")
            pending = memoryview(encoded)
            while pending:
                written = os.write(fd, pending)
                if written <= 0:
                    raise OSError("Short write")
                pending = pending[written:]
        finally:
            os.close(fd)
    except Exception:
        diagnostic("observation could not be saved")


def rendered_metadata(skills) -> tuple[list[dict], str]:
    from memflow.skill_context import selected_skill_metadata

    # One catalog contains results from a single query and scoring path.
    score_kind = (
        HYBRID_SCORE if skills and skills[0].candidate.rrf_fused else DENSE_SCORE
    )
    rows = []
    for rank, skill in enumerate(skills, 1):
        metadata = selected_skill_metadata(skill)
        rows.append(
            {
                "id": metadata["id"],
                "name": str(metadata["name"]),
                "rank": rank,
                "score": metadata["score"],
            }
        )
    return rows, score_kind


def finite_score(value) -> bool:
    try:
        return type(value) in {int, float} and math.isfinite(value)
    except OverflowError:
        return False


def valid_skills(rows) -> bool:
    return (
        isinstance(rows, list)
        and all(
            isinstance(row, dict)
            and isinstance(row.get("id"), str)
            and bool(row["id"])
            and isinstance(row.get("name"), str)
            and type(row.get("rank")) is int
            and row["rank"] == rank
            and finite_score(row.get("score"))
            for rank, row in enumerate(rows, 1)
        )
        and len({row["id"] for row in rows}) == len(rows)
    )


class Observer:
    def __init__(self, payload: dict, plugin: str):
        self.active = enabled()
        self.payload = payload
        self.plugin = plugin

    def event(self, kind: str, **fields) -> None:
        if not self.active:
            return
        try:
            record = {
                "schema_version": 1,
                "event_id": str(uuid.uuid4()),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "event": kind,
                "plugin": self.plugin,
                "session_id": self.payload.get("session_id"),
                "prompt_id": self._id("prompt_id"),
                "source": source_identity(self.plugin),
                **fields,
            }
            if self._id("agent_id"):
                record["agent_id"] = self._id("agent_id")
            append(record)
        except Exception:
            diagnostic("observation could not be saved")

    def _id(self, key: str) -> str | None:
        value = self.payload.get(key)
        return value if isinstance(value, str) and value else None

    def prompt(self) -> None:
        self.event("prompt", prompt=self.payload.get("prompt", ""))

    def read(self) -> None:
        if (
            self.payload.get("tool_name")
            != f"mcp__plugin_{self.plugin}_memflow__read_skill"
        ):
            return
        tool_input = self.payload.get("tool_input")
        skill_id = tool_input.get("skill_id") if isinstance(tool_input, dict) else None
        if isinstance(skill_id, str) and skill_id:
            self.event(
                "read_skill_called",
                skill_id=skill_id,
                tool_use_id=self._id("tool_use_id"),
            )

    def catalog(
        self, text: str, skills: list | None, score_kind: str = DENSE_SCORE
    ) -> None:
        complete = valid_skills(skills)
        self.event(
            "catalog",
            text=text,
            skills=skills if complete else [],
            score_kind=score_kind,
            metadata_complete=complete,
        )

    def unavailable(
        self,
        rendering_format: str | None = None,
        *,
        reason: str = "non_catalog_rendering",
    ) -> None:
        self.event(
            "catalog_unavailable",
            reason=reason,
            **({"rendering_format": rendering_format} if rendering_format else {}),
        )
