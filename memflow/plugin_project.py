# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Resolve session paths before consulting project-local state."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

DEFAULT_CONFIG_PATH = ".memflow/claude-hook.json"
READ_SKILL_TOOL_NAME = "mcp__plugin_memflow-local_memflow__read_skill"


def session_project(
    hook_cwd: str | None = None, *, environ: Mapping[str, str] | None = None
) -> Path:
    env = os.environ if environ is None else environ
    raw = (
        env.get("CLAUDE_PROJECT_DIR")
        or env.get("MEMFLOW_PLUGIN_INITIAL_CWD")
        or hook_cwd
    )
    if not raw or not Path(raw).is_absolute():
        raise ValueError(
            "Session project is unknown; restart Claude from the project directory."
        )
    project = Path(raw).resolve(strict=True)
    if not project.is_dir():
        raise ValueError(
            "Session project is unavailable; restart Claude from the project directory."
        )
    return project


def source_path(value: str, project: Path) -> Path:
    path = Path(value).expanduser()
    # Leave the final component intact so collection can reject SKILL.md links.
    absolute = project / path
    return absolute.parent.resolve() / absolute.name
