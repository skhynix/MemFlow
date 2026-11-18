# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Typed, non-persisted connection settings supplied by Claude Code."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from urllib.parse import urlsplit

from memflow.bundles import (
    DEFAULT_MAX_BYTES,
    DEFAULT_MAX_FILES,
    DEFAULT_REQUEST_BYTES,
    positive_integer,
)
from memflow.embedding_limits import DEFAULT_EMBEDDING_MAX_TOKENS


class ConfigurationError(ValueError):
    """A safe diagnostic containing field names, never rejected values."""


def _required(values: Mapping[str, str], name: str) -> str:
    value = values.get(name, "")
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"Configure {name} through /plugin configure.")
    return value.strip()


def _url(values: Mapping[str, str], name: str) -> str:
    value = _required(values, name)
    try:
        parsed = urlsplit(value)
        valid = (
            parsed.scheme in {"http", "https"}
            and parsed.hostname
            and parsed.username is None
            and parsed.password is None
            and not parsed.query
            and not parsed.fragment
            and not any(c.isspace() or ord(c) < 32 for c in value)
        )
        parsed.port
    except ValueError:
        valid = False
    if not valid:
        raise ConfigurationError(
            f"{name} must be an HTTP(S) URL without credentials, query, or fragment."
        )
    return value.rstrip("/")


@dataclass(frozen=True)
class PluginSettings:
    qdrant_url: str = field(repr=False)
    qdrant_collection: str
    embedding_base_url: str = field(repr=False)
    embedding_model: str
    embedding_dimensions: int
    qdrant_api_key: str = field(default="", repr=False)
    embedding_api_key: str = field(default="", repr=False)

    embedding_max_tokens: int = DEFAULT_EMBEDDING_MAX_TOKENS
    skill_max_bytes: int = DEFAULT_MAX_BYTES
    skill_max_files: int = DEFAULT_MAX_FILES
    qdrant_max_request_bytes: int = DEFAULT_REQUEST_BYTES

    search_mode: str = "dense"

    def __post_init__(self) -> None:
        if self.search_mode not in ("dense", "hybrid"):
            raise ConfigurationError("search_mode must be dense or hybrid.")

    @classmethod
    def from_values(cls, values: Mapping[str, str]) -> PluginSettings:
        collection = values.get("qdrant_collection", "memflow_skills")
        if not isinstance(collection, str) or not re.fullmatch(
            r"[A-Za-z0-9_-]{1,255}", collection
        ):
            raise ConfigurationError(
                "qdrant_collection must contain 1-255 letters, digits, '_' or '-'."
            )
        try:
            dim = Decimal(_required(values, "embedding_dimensions"))
            if not dim.is_finite() or dim < 1 or dim != dim.to_integral_value():
                raise ValueError
            dimensions = int(dim)
        except (InvalidOperation, ValueError):
            raise ConfigurationError(
                "embedding_dimensions must be a positive integer. "
                "Use /plugin configure."
            ) from None
        keys = {}
        for name in ("qdrant_api_key", "embedding_api_key"):
            value = values.get(name, "")
            if not isinstance(value, str) or any(ord(c) < 32 for c in value):
                raise ConfigurationError(f"{name} must be a single-line string.")
            keys[name] = value
        limits = {}
        for name in (
            "embedding_max_tokens",
            "skill_max_bytes",
            "skill_max_files",
            "qdrant_max_request_bytes",
        ):
            try:
                limits[name] = positive_integer(
                    values.get(name, cls.__dataclass_fields__[name].default), name
                )
            except ValueError as exc:
                raise ConfigurationError(str(exc)) from None
        return cls(
            qdrant_url=_url(values, "qdrant_url"),
            qdrant_collection=collection,
            embedding_base_url=_url(values, "embedding_base_url"),
            embedding_model=_required(values, "embedding_model"),
            embedding_dimensions=dimensions,
            search_mode=values.get("search_mode", "dense"),
            **keys,
            **limits,
        )

    @classmethod
    def from_environment(
        cls, transport: str, environ: Mapping[str, str] | None = None
    ) -> PluginSettings:
        """Read only the declared transport; legacy variables are never fallback."""
        prefixes = {"hook": "CLAUDE_PLUGIN_OPTION_", "mcp": "MEMFLOW_PLUGIN_"}
        if transport not in prefixes:
            raise ValueError("Unknown plugin configuration transport")
        env = os.environ if environ is None else environ
        prefix = prefixes[transport]
        return cls.from_values(
            {
                name: env[prefix + name.upper()]
                for name in cls.__dataclass_fields__
                if prefix + name.upper() in env
            }
        )
