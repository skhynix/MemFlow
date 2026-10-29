# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Collect and validate portable skill file sets independently of search text."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

# MemFlow operational defaults, not Agent Skills format restrictions. Encoded
# requests have a separate budget because Base64, vectors and metadata add bytes.
DEFAULT_MAX_BYTES = 10 * 1024 * 1024
DEFAULT_MAX_FILES = 1000
DEFAULT_REQUEST_BYTES = 32 * 1024 * 1024


def positive_integer(value: Any, name: str) -> int:
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class BundleLimits:
    max_bytes: int = DEFAULT_MAX_BYTES
    max_files: int = DEFAULT_MAX_FILES

    def __post_init__(self) -> None:
        for name in ("max_bytes", "max_files"):
            value = getattr(self, name)
            if type(value) is not int:
                raise ValueError(f"{name} must be a positive integer")
            positive_integer(value, name)

    @classmethod
    def from_environment(cls) -> BundleLimits:
        return cls(
            max_bytes=positive_integer(
                os.getenv("MEMFLOW_SKILL_MAX_BYTES", str(DEFAULT_MAX_BYTES)),
                "MEMFLOW_SKILL_MAX_BYTES",
            ),
            max_files=positive_integer(
                os.getenv("MEMFLOW_SKILL_MAX_FILES", str(DEFAULT_MAX_FILES)),
                "MEMFLOW_SKILL_MAX_FILES",
            ),
        )


def bundle_digest(bundle: dict[str, Any]) -> str:
    manifest = {
        "directories": bundle["directories"],
        "files": [
            {key: value for key, value in item.items() if key != "data"}
            for item in bundle["files"]
        ],
    }
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _signature(info: os.stat_result) -> tuple[int, ...]:
    return (
        info.st_dev,
        info.st_ino,
        info.st_mode,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def collect_bundle(root: Path, limits: BundleLimits) -> dict[str, Any]:
    """Read each regular file once, rejecting observed changes and unsafe types.

    Descriptor-relative opens prevent replaced directory entries from redirecting
    collection through a symlink. This is not a filesystem transaction snapshot.
    """
    files: list[dict[str, Any]] = []
    directories: list[str] = []
    total = 0

    def visit(directory_fd: int, prefix: str) -> None:
        nonlocal total
        before = os.fstat(directory_fd)
        # Git tracking is not a skill dependency graph: include ignored files
        # and .gitignore itself, without interpreting any ignore rules.
        for name in sorted(os.listdir(directory_fd)):
            if name == ".git":
                # A skill root may itself be a Git repository. Exclude history
                # and administrative data before inspecting or traversing it.
                continue
            relative = f"{prefix}/{name}" if prefix else name
            _safe_path(relative)
            info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            if stat.S_ISDIR(info.st_mode):
                fd = os.open(
                    name,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                    dir_fd=directory_fd,
                )
                try:
                    if _signature(info) != _signature(os.fstat(fd)):
                        raise ValueError(
                            f"Skill entry changed during collection: {relative}"
                        )
                    directories.append(relative)
                    visit(fd, relative)
                finally:
                    os.close(fd)
            elif stat.S_ISREG(info.st_mode):
                if len(files) >= limits.max_files:
                    raise ValueError(
                        f"Skill file count exceeds max_files={limits.max_files}"
                    )
                if total + info.st_size > limits.max_bytes:
                    raise ValueError(f"Skill bytes exceed max_bytes={limits.max_bytes}")
                fd = os.open(
                    name,
                    os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                    dir_fd=directory_fd,
                )
                with os.fdopen(fd, "rb") as handle:
                    if _signature(info) != _signature(os.fstat(handle.fileno())):
                        raise ValueError(
                            f"Skill entry changed during collection: {relative}"
                        )
                    chunks = []
                    while chunk := handle.read(
                        min(1024 * 1024, limits.max_bytes - total + 1)
                    ):
                        total += len(chunk)
                        if total > limits.max_bytes:
                            raise ValueError(
                                f"Skill bytes exceed max_bytes={limits.max_bytes}"
                            )
                        chunks.append(chunk)
                    if _signature(info) != _signature(os.fstat(handle.fileno())):
                        raise ValueError(
                            f"Skill file changed during collection: {relative}"
                        )
                data = b"".join(chunks)
                if len(data) != info.st_size:
                    raise ValueError(
                        f"Skill file changed during collection: {relative}"
                    )
                files.append(
                    {
                        "path": relative,
                        "data": base64.b64encode(data).decode("ascii"),
                        "size": len(data),
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "executable": bool(info.st_mode & 0o111),
                    }
                )
            else:
                raise ValueError(
                    f"Unsupported skill entry (symlink or special file): {relative}"
                )
        if _signature(before) != _signature(os.fstat(directory_fd)):
            raise ValueError(
                f"Skill directory changed during collection: {prefix or '.'}"
            )

    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        visit(fd, "")
    finally:
        os.close(fd)
    bundle = {
        "files": sorted(files, key=lambda item: item["path"]),
        "directories": sorted(directories),
    }
    bundle["digest"] = bundle_digest(bundle)
    return bundle


def _safe_path(value: Any) -> str:
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise ValueError("Invalid bundle relative path")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(f"Bundle paths must be valid UTF-8: {value!r}") from None
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or path.as_posix() != value
        or any(part in {"..", ".", ".git"} for part in path.parts)
        or not path.parts
    ):
        raise ValueError(f"Unsafe bundle relative path: {value!r}")
    return value


def validate_bundle(bundle: Any, content: str | None = None) -> dict[str, bytes]:
    """Validate the entire persisted set before any local file is created."""
    if not isinstance(bundle, dict) or set(bundle) != {
        "files",
        "directories",
        "digest",
    }:
        raise ValueError("Missing or invalid skill bundle")
    if not isinstance(bundle["files"], list) or not isinstance(
        bundle["directories"], list
    ):
        raise ValueError("Invalid bundle entries")
    directories = [_safe_path(value) for value in bundle["directories"]]
    if directories != sorted(set(directories)):
        raise ValueError("Duplicate or unsorted bundle directories")
    directory_set = set(directories)
    decoded: dict[str, bytes] = {}
    for item in bundle["files"]:
        if not isinstance(item, dict) or set(item) != {
            "path",
            "data",
            "size",
            "sha256",
            "executable",
        }:
            raise ValueError("Invalid bundle file")
        path = _safe_path(item["path"])
        if path in decoded or path in directory_set:
            raise ValueError(f"Duplicate or conflicting bundle path: {path}")
        if (
            type(item["size"]) is not int
            or item["size"] < 0
            or type(item["executable"]) is not bool
        ):
            raise ValueError(f"Invalid bundle attributes: {path}")
        try:
            data = base64.b64decode(item["data"], validate=True)
            canonical = base64.b64encode(data).decode("ascii")
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid bundle Base64: {path}") from exc
        if (
            canonical != item["data"]
            or len(data) != item["size"]
            or hashlib.sha256(data).hexdigest() != item["sha256"]
        ):
            raise ValueError(f"Bundle integrity mismatch: {path}")
        decoded[path] = data
    if list(decoded) != sorted(decoded):
        raise ValueError("Unsorted bundle files")
    for value in [*directories, *decoded]:
        for parent in PurePosixPath(value).parents:
            if str(parent) != "." and str(parent) not in directory_set:
                raise ValueError(f"Missing or conflicting bundle directory: {parent}")
    if bundle_digest(bundle) != bundle["digest"]:
        raise ValueError("Bundle digest mismatch")
    if "SKILL.md" not in decoded:
        raise ValueError("Bundle must contain SKILL.md")
    text = decoded["SKILL.md"].decode("utf-8")
    if content is not None and text != content:
        raise ValueError("Bundle SKILL.md does not match stored content")
    return decoded
