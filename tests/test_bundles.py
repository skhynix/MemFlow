# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

import base64
import os

import pytest

from memflow.bundles import BundleLimits, collect_bundle, validate_bundle
from memflow.models import skill_search_text
from memflow.skills import load_skill


def test_collection_preserves_full_root_and_git_policy(tmp_path):
    original = {
        "SKILL.md": b"---\r\nname: example\r\n---\r\n# Body\x00\r\n",
        ".hidden": b"hidden",
        ".gitignore": b"ignored*\n",
        "ignored.bin": bytes(range(256)),
        "arbitrary/nested/run": b"#!/bin/sh\ncat ../data\n",
        "empty": b"",
    }
    for name, data in original.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    (tmp_path / "arbitrary/nested/run").chmod(0o751)
    (tmp_path / "empty-dir").mkdir()
    (tmp_path / ".git").symlink_to(tmp_path / "absent", target_is_directory=True)
    (tmp_path / "arbitrary/.git").mkdir()
    (tmp_path / "arbitrary/.git/secret").write_text("history")
    record = load_skill(tmp_path)
    assert validate_bundle(record.bundle, record.content) == original
    assert "empty-dir" in record.bundle["directories"]
    assert next(f for f in record.bundle["files"] if f["path"].endswith("run"))[
        "executable"
    ]
    assert "hidden" not in skill_search_text(record)
    before = record.bundle["digest"]
    os.utime(tmp_path / "SKILL.md", (1, 1))
    assert load_skill(tmp_path).bundle["digest"] == before
    (tmp_path / "arbitrary/nested/run").chmod(0o644)
    assert load_skill(tmp_path).bundle["digest"] != before


@pytest.mark.parametrize("target", ["SKILL.md", "missing", "outside", "directory"])
def test_collection_rejects_all_symlink_targets(tmp_path, target):
    root = tmp_path / "root"
    root.mkdir()
    (root / "SKILL.md").write_text("# Skill")
    (tmp_path / "outside").write_text("secret")
    (root / "directory").mkdir()
    destination = tmp_path / target if target == "outside" else root / target
    (root / "link").symlink_to(destination)
    with pytest.raises(ValueError, match="symlink"):
        load_skill(root)


def test_skill_md_symlink_is_not_resolved_before_collection(tmp_path):
    (tmp_path / "real").write_text("# Skill")
    (tmp_path / "SKILL.md").symlink_to(tmp_path / "real")
    with pytest.raises(ValueError, match="symlink"):
        load_skill(tmp_path / "SKILL.md")


def test_special_file_is_rejected(tmp_path):
    (tmp_path / "SKILL.md").write_text("# Skill")
    os.mkfifo(tmp_path / "fifo")
    with pytest.raises(ValueError, match="special"):
        load_skill(tmp_path)


@pytest.mark.parametrize("directory", [False, True])
def test_non_utf8_filenames_are_rejected_during_collection(tmp_path, directory):
    (tmp_path / "SKILL.md").write_text("# Skill")
    entry = tmp_path / os.fsdecode(b"bad\xffname")
    if directory:
        entry.mkdir()
    else:
        entry.write_bytes(b"resource")
    with pytest.raises(ValueError, match="paths must be valid UTF-8") as error:
        load_skill(tmp_path)
    # The diagnostic itself must remain serializable by the MCP transport.
    str(error.value).encode("utf-8")


def test_limits_apply_to_actual_source_bytes_and_file_count(tmp_path):
    (tmp_path / "SKILL.md").write_bytes(b"1234")
    (tmp_path / "empty-dir").mkdir()
    assert load_skill(tmp_path, limits=BundleLimits(4, 1)).bundle
    with pytest.raises(ValueError, match="max_bytes=3"):
        load_skill(tmp_path, limits=BundleLimits(3, 1))
    (tmp_path / "empty").touch()
    with pytest.raises(ValueError, match="max_files=1"):
        load_skill(tmp_path, limits=BundleLimits(4, 1))
    assert load_skill(tmp_path, limits=BundleLimits(4, 2)).bundle


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "", "1.5", "bad"])
def test_invalid_limits_fail(value):
    with pytest.raises(ValueError, match="positive integer"):
        BundleLimits(max_bytes=value)


def test_python_environment_limits(tmp_path, monkeypatch):
    (tmp_path / "SKILL.md").write_text("1234")
    monkeypatch.setenv("MEMFLOW_SKILL_MAX_BYTES", "3")
    with pytest.raises(ValueError, match="max_bytes=3"):
        load_skill(tmp_path)
    monkeypatch.setenv("MEMFLOW_SKILL_MAX_BYTES", "bad")
    with pytest.raises(ValueError, match="MEMFLOW_SKILL_MAX_BYTES"):
        load_skill(tmp_path)


def test_read_failure_aborts_collection(tmp_path, monkeypatch):
    (tmp_path / "SKILL.md").write_text("# Skill")
    real_open = os.open

    def fail(path, *args, **kwargs):
        if path == "SKILL.md":
            raise PermissionError("unreadable")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", fail)
    with pytest.raises(PermissionError):
        collect_bundle(tmp_path, BundleLimits())


def test_observed_change_aborts_collection(tmp_path, monkeypatch):
    (tmp_path / "SKILL.md").write_text("# Skill")
    original = os.fstat
    count = 0

    def changed(fd):
        nonlocal count
        count += 1
        if count == 3:
            (tmp_path / "SKILL.md").write_text("changed contents")
        return original(fd)

    monkeypatch.setattr(os, "fstat", changed)
    with pytest.raises(ValueError, match="changed"):
        collect_bundle(tmp_path, BundleLimits())


def test_digest_ignores_source_location(tmp_path):
    bundles = []
    for name in ("first", "second"):
        root = tmp_path / name
        root.mkdir()
        (root / "SKILL.md").write_bytes(b"same")
        bundles.append(load_skill(root).bundle)
    assert bundles[0] == bundles[1]
    assert base64.b64decode(bundles[0]["files"][0]["data"]) == b"same"
