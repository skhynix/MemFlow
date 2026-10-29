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


@pytest.mark.parametrize(
    "corruption",
    [
        "base64",
        "size",
        "hash",
        "digest",
        "absolute",
        "traversal",
        "duplicate",
        "collision",
        "parent-file",
        "content",
    ],
)
def test_corrupt_bundles_fail_before_download(tmp_path, corruption):
    from memflow.bundles import bundle_digest
    from memflow.skill_files import SkillDownloads

    (tmp_path / "SKILL.md").write_text("# Skill")
    record = load_skill(tmp_path)
    bundle = record.bundle
    item = bundle["files"][0]
    if corruption == "base64":
        item["data"] = "!!!!"
    elif corruption == "size":
        item["size"] += 1
    elif corruption == "hash":
        item["sha256"] = "a" * 64
    elif corruption == "digest":
        bundle["digest"] = "b" * 64
    elif corruption == "absolute":
        item["path"] = "/tmp/escape"
    elif corruption == "traversal":
        item["path"] = "../escape"
    elif corruption == "duplicate":
        bundle["files"].append(dict(item))
    elif corruption == "collision":
        bundle["directories"] = ["SKILL.md"]
    elif corruption == "parent-file":
        bundle["directories"] = ["SKILL.md/child"]
    elif corruption == "content":
        record.content = "different"
    if corruption != "digest":
        bundle["digest"] = bundle_digest(bundle)
    downloads = SkillDownloads()
    with pytest.raises(ValueError):
        downloads.restore(record)
    assert not downloads._roots


@pytest.mark.parametrize("directory", [False, True])
def test_non_utf8_stored_paths_fail_before_download(tmp_path, directory):
    from memflow.bundles import bundle_digest
    from memflow.skill_files import SkillDownloads

    (tmp_path / "SKILL.md").write_text("# Skill")
    (tmp_path / "resource").write_bytes(b"data")
    record = load_skill(tmp_path)
    if directory:
        record.bundle["directories"] = ["bad\udcffname"]
    else:
        record.bundle["files"][1]["path"] = "bad\udcffname"
    record.bundle["digest"] = bundle_digest(record.bundle)
    downloads = SkillDownloads()
    with pytest.raises(ValueError, match="paths must be valid UTF-8"):
        downloads.restore(record)
    assert not downloads._roots


def test_restore_preserves_bytes_structure_and_exec_without_special_permissions(
    tmp_path,
):
    from memflow.skill_files import SkillDownloads

    (tmp_path / "SKILL.md").write_bytes(b"# Skill\x00\r\n")
    (tmp_path / "run").write_bytes(b"#!/bin/sh\n")
    (tmp_path / "run").chmod(0o6755)
    (tmp_path / "empty").mkdir()
    record = load_skill(tmp_path)
    downloads = SkillDownloads()
    root = downloads.restore(record)
    try:
        assert (root / "SKILL.md").read_bytes() == record.content.encode()
        assert (root / "empty").is_dir()
        assert (root / "run").stat().st_mode & 0o7777 == 0o700
        assert (root / "SKILL.md").stat().st_mode & 0o7777 == 0o600
    finally:
        downloads.cleanup()
    assert not root.exists()


def test_write_failure_cleans_partial_directory(tmp_path, monkeypatch):
    from pathlib import Path

    from memflow.skill_files import SkillDownloads

    (tmp_path / "SKILL.md").write_text("# Skill")
    record = load_skill(tmp_path)
    downloads = SkillDownloads()
    original = Path.open
    roots = []

    def fail(path, *args, **kwargs):
        if args == ("xb",):
            roots.append(path.parent)
            raise OSError("disk full")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail)
    with pytest.raises(OSError, match="disk full"):
        downloads.restore(record)
    assert roots and all(not root.exists() for root in roots)
    assert not downloads._roots


def test_cleanup_failure_is_logged_and_retried(tmp_path, monkeypatch, caplog):
    import shutil

    from memflow.skill_files import SkillDownloads

    (tmp_path / "SKILL.md").write_text("# Skill")
    downloads = SkillDownloads()
    root = downloads.restore(load_skill(tmp_path))
    with monkeypatch.context() as patch:
        patch.setattr(
            shutil, "rmtree", lambda path: (_ for _ in ()).throw(OSError("busy"))
        )
        downloads.cleanup()
    assert root.exists()
    assert "Could not clean up" in caplog.text
    downloads.cleanup()
    assert not root.exists()
