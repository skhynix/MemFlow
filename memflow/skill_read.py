# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Exact-ID skill reads shared by local and remote transports."""

from __future__ import annotations

from typing import TYPE_CHECKING

from memflow.models import SkillRecord

if TYPE_CHECKING:
    from memflow.store import BaseStore


def lookup_skill(store: BaseStore, skill_id: str) -> SkillRecord:
    """Fetch a complete, non-blocked record without touching the filesystem."""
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
    governance = record.metadata.get("governance", {})
    if isinstance(governance, dict) and (
        governance.get("trust_state") == "blocked"
        or governance.get("mode") == "blocked"
    ):
        raise PermissionError(f"skill is blocked: {skill_id}")
    if record.bundle is None:
        raise ValueError(
            "Skill has no stored file bundle; re-register it from its source."
        )
    return record


def skill_read_metadata(record: SkillRecord) -> dict[str, str]:
    """Return public read fields, excluding paths and supporting file contents."""
    skill = record.metadata.get("skill", {})
    governance = record.metadata.get("governance", {})
    if not isinstance(skill, dict):
        skill = {}
    if not isinstance(governance, dict):
        governance = {}
    return {
        "id": record.id,
        "name": str(skill.get("name") or record.title),
        "content": record.content,
        "trust_mode": (
            "instruction" if governance.get("mode") == "instruction" else "data"
        ),
    }
