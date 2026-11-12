# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Restoration primitives leave successful directories with their caller."""

from pathlib import Path

import pytest

from memflow.skill_files import restore_bundle
from memflow.skill_read import lookup_skill
from tests.fakes import FakeSkillStore
from tests.test_mcp_server import _skill_record


def test_lookup_does_not_restore_and_rejects_wrong_identity():
    record = _skill_record()
    store = FakeSkillStore()
    store.add(record)
    assert lookup_skill(store, record.id) is record
    store.records["other"] = record
    with pytest.raises(ValueError, match="skill not found"):
        lookup_skill(store, "other")


def test_restore_retains_owned_files_and_rejects_existing_root(tmp_path):
    record = _skill_record()
    root = tmp_path / "owned"
    restore_bundle(record.bundle, record.content, root)
    assert (root / "SKILL.md").read_text() == record.content
    with pytest.raises(FileExistsError):
        restore_bundle(record.bundle, record.content, root)
    assert (root / "SKILL.md").read_text() == record.content


def test_restore_removes_partial_output_after_write_failure(tmp_path, monkeypatch):
    record = _skill_record()
    root = tmp_path / "owned"

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(Path, "chmod", fail)
    with pytest.raises(OSError, match="disk full"):
        restore_bundle(record.bundle, record.content, root)
    assert not root.exists()


def test_restore_rejects_corruption_before_creating_destination(tmp_path):
    record = _skill_record()
    record.bundle["files"][0]["data"] = "AAAA"
    root = tmp_path / "owned"
    with pytest.raises(ValueError):
        restore_bundle(record.bundle, record.content, root)
    assert not root.exists()
