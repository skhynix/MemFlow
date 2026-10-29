# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib

import pytest

from memflow.manager import MemFlow
from memflow.models import SearchResult, SkillRecord
from memflow.skills import (
    build_resource_manifest,
    build_skill_metadata,
    indexed_skill_render_parts,
    load_skill,
    parse_skill_frontmatter,
    skill_id,
)
from tests.fakes import FakeSkillStore


def _write_skill(root, text: str) -> str:
    source = root / "SKILL.md"
    source.write_text(text, encoding="utf-8")
    return text


def test_parse_skill_frontmatter_with_supported_and_unknown_fields():
    text = (
        "---\n"
        "name: commit-craft\n"
        "description: Split commits.\n"
        "tags: [git, commits]\n"
        "aliases: [patch series]\n"
        "custom_hint: keep me\n"
        "---\n"
        "# Commit Craft\n"
    )

    frontmatter, body = parse_skill_frontmatter(text)

    assert frontmatter["name"] == "commit-craft"
    assert frontmatter["tags"] == ["git", "commits"]
    assert frontmatter["custom_hint"] == "keep me"
    assert body == "# Commit Craft\n"


def test_parse_skill_frontmatter_missing_returns_full_text():
    text = "# Skill\n\nNo frontmatter."

    frontmatter, body = parse_skill_frontmatter(text)

    assert frontmatter == {}
    assert body == text


def test_parse_skill_frontmatter_rejects_invalid_yaml():
    with pytest.raises(ValueError, match="Invalid SKILL.md frontmatter"):
        parse_skill_frontmatter("---\nname: [unterminated\n---\n# Body\n")


def test_parse_skill_frontmatter_rejects_non_mapping_yaml():
    with pytest.raises(ValueError, match="frontmatter must be a mapping"):
        parse_skill_frontmatter("---\n- item\n---\n# Body\n")


def test_build_resource_manifest_records_only_auxiliary_manifests(tmp_path):
    root = tmp_path / "commit-craft"
    scripts = root / "scripts"
    references = root / "references"
    assets = root / "assets"
    scripts.mkdir(parents=True)
    references.mkdir()
    assets.mkdir()
    script = scripts / "split.py"
    reference = references / "guide.md"
    asset = assets / "diagram.txt"
    script.write_text("print('split')\n", encoding="utf-8")
    reference.write_text("# Guide\n", encoding="utf-8")
    asset.write_text("asset\n", encoding="utf-8")

    manifest = build_resource_manifest(root)

    assert manifest["has_aux_files"] is True
    assert manifest["scripts"][0] == {
        "path": "scripts/split.py",
        "sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "size": script.stat().st_size,
    }
    assert set(manifest["references"][0]) == {"path", "sha256", "size"}
    assert set(manifest["assets"][0]) == {"path", "sha256", "size"}


def test_standalone_manifest_ignores_registration_limits_and_unrelated_entries(
    tmp_path, monkeypatch
):
    from memflow.bundles import BundleLimits

    (tmp_path / "SKILL.md").write_text("# Skill")
    (tmp_path / "scripts").mkdir()
    script = tmp_path / "scripts/run"
    script.write_bytes(b"script")
    (tmp_path / "large.bin").write_bytes(b"x" * 32)
    (tmp_path / "link").symlink_to(script)
    monkeypatch.setenv("MEMFLOW_SKILL_MAX_BYTES", "1")
    monkeypatch.setenv("MEMFLOW_SKILL_MAX_FILES", "1")
    manifest = build_resource_manifest(tmp_path)
    assert manifest["scripts"] == [
        {
            "path": "scripts/run",
            "sha256": hashlib.sha256(b"script").hexdigest(),
            "size": 6,
        }
    ]
    with pytest.raises(ValueError, match="symlink"):
        load_skill(tmp_path, limits=BundleLimits())


def test_standalone_manifest_resolves_root_and_keeps_contained_file_links(tmp_path):
    root = tmp_path / "skill"
    (root / "scripts").mkdir(parents=True)
    resource = root / "resource"
    resource.write_bytes(b"data")
    (root / "scripts/inside").symlink_to(resource)
    outside = tmp_path / "outside"
    outside.write_bytes(b"outside")
    (root / "scripts/outside").symlink_to(outside)
    alias = tmp_path / "alias"
    alias.symlink_to(root, target_is_directory=True)
    assert build_resource_manifest(alias)["scripts"] == [
        {"path": "resource", "sha256": hashlib.sha256(b"data").hexdigest(), "size": 4}
    ]


def test_registration_resource_metadata_uses_the_full_captured_bundle(tmp_path):
    (tmp_path / "SKILL.md").write_text("# Skill")
    (tmp_path / "resource.bin").write_bytes(b"data")
    assert build_resource_manifest(tmp_path)["has_aux_files"] is False
    record = load_skill(tmp_path)
    assert record.metadata["skill"]["resources"]["has_aux_files"] is True
    assert [item["path"] for item in record.bundle["files"]] == [
        "SKILL.md",
        "resource.bin",
    ]


def test_load_extracts_only_markdown_from_the_captured_bytes(tmp_path, monkeypatch):
    import base64

    import memflow.skills as skills_module
    from memflow.bundles import validate_bundle

    original = b"# Captured\r\nNUL: \x00\r\n"
    (tmp_path / "SKILL.md").write_bytes(original)
    (tmp_path / "resource").write_bytes(b"x" * (256 * 1024))
    collect = skills_module.collect_bundle
    decode = base64.b64decode
    decoded_sizes = []

    def collect_then_change(*args):
        bundle = collect(*args)
        (tmp_path / "SKILL.md").write_bytes(b"# Changed")
        return bundle

    def track_decode(*args, **kwargs):
        result = decode(*args, **kwargs)
        decoded_sizes.append(len(result))
        return result

    with monkeypatch.context() as patch:
        patch.setattr(skills_module, "collect_bundle", collect_then_change)
        patch.setattr(base64, "b64decode", track_decode)
        record = load_skill(tmp_path)
    assert record.content.encode() == original
    assert decoded_sizes == [len(original)]
    assert validate_bundle(record.bundle, record.content)["SKILL.md"] == original


def test_load_rejects_markdown_removed_before_collection(tmp_path, monkeypatch):
    import memflow.skills as skills_module

    source = tmp_path / "SKILL.md"
    source.write_text("# Skill")
    collect = skills_module.collect_bundle

    def collect_after_removal(*args):
        source.unlink()
        return collect(*args)

    monkeypatch.setattr(skills_module, "collect_bundle", collect_after_removal)
    with pytest.raises(ValueError, match="Bundle must contain SKILL.md"):
        load_skill(tmp_path)


def test_load_skill_from_directory_preserves_raw_content_and_metadata(tmp_path):
    root = tmp_path / "commit-craft"
    root.mkdir()
    source_text = _write_skill(
        root,
        "---\n"
        "name: commit-craft\n"
        "description: Split code changes into coherent commits.\n"
        "category: development\n"
        "tags: [git, commits]\n"
        "aliases: [patch series]\n"
        "file_patterns: ['*.py']\n"
        "tools: [git]\n"
        "unknown: preserved\n"
        "---\n"
        "# Commit Craft\n\n"
        "Use focused commits.\n",
    )

    record = load_skill(root, user_id="alice", trust_state="trusted")

    assert record.id == skill_id(root / "SKILL.md", "commit-craft")
    assert record.title == "commit-craft"
    assert record.content == source_text
    assert record.user_id == "alice"
    assert record.category == "development"
    assert record.tags == ["git", "commits"]
    assert record.kind == "skill"
    assert record.source_path == str((root / "SKILL.md").resolve())
    skill = record.metadata["skill"]
    assert skill["root_path"] == str(root.resolve())
    assert skill["source_path"] == record.source_path
    assert skill["relative_path"].endswith("commit-craft/SKILL.md")
    assert skill["frontmatter"]["unknown"] == "preserved"
    assert skill["aliases"] == ["patch series"]
    assert skill["file_patterns"] == ["*.py"]
    assert skill["tools"] == ["git"]
    assert skill["sha256"] == hashlib.sha256(source_text.encode()).hexdigest()
    assert record.metadata["governance"]["trust_state"] == "trusted"
    assert record.metadata["governance"]["mode"] == "instruction"
    assert record.metadata["governance"]["warnings"] == []
    index = record.metadata["index"]
    body = "# Commit Craft\n\nUse focused commits.\n"
    assert index["frontmatter_present"] is True
    assert index["body_offset"] == source_text.index(body)
    assert index["body_start_line"] == 11
    assert index["body_sha256"] == hashlib.sha256(body.encode()).hexdigest()
    assert index["search_text_sha256"]


def test_build_skill_metadata_records_body_index_without_frontmatter(tmp_path):
    root = tmp_path / "simple-skill"
    root.mkdir()
    source = root / "SKILL.md"
    source_text = _write_skill(root, "# Simple\n\nBody\n")

    metadata = build_skill_metadata(
        root_path=root.resolve(),
        source_path=source.resolve(),
        raw_text=source_text,
        frontmatter={},
        trust_state="trusted",
    )

    index = metadata["index"]
    assert index["frontmatter_present"] is False
    assert index["body_offset"] == 0
    assert index["body_start_line"] == 1
    assert index["body_sha256"] == hashlib.sha256(source_text.encode()).hexdigest()


def test_indexed_skill_render_parts_uses_body_offset_and_legacy_fallback(tmp_path):
    root = tmp_path / "render-skill"
    root.mkdir()
    source_text = _write_skill(
        root,
        "---\nname: render-skill\n---\n# Render Skill\n\nPINEAPPLE_MARKER\n",
    )
    record = load_skill(root, trust_state="trusted")

    frontmatter, body, warnings = indexed_skill_render_parts(record)

    assert frontmatter["name"] == "render-skill"
    assert body == "# Render Skill\n\nPINEAPPLE_MARKER\n"
    assert warnings == ()

    legacy_record = SkillRecord(
        title=record.title,
        content=source_text,
        id=record.id,
        kind="skill",
        metadata={"skill": record.metadata["skill"], "index": {}},
    )

    legacy_frontmatter, legacy_body, legacy_warnings = indexed_skill_render_parts(
        legacy_record
    )

    assert legacy_frontmatter["name"] == "render-skill"
    assert legacy_body == source_text
    assert legacy_warnings == (f"legacy_skill_render_metadata_missing:{record.id}",)


@pytest.mark.parametrize(
    ("trust_state", "mode", "warning_fragment"),
    [
        ("trusted", "instruction", None),
        ("unknown", "data", "unknown"),
        ("blocked", "blocked", "blocked"),
    ],
)
def test_load_skill_governance_mode_tracks_trust_state(
    tmp_path, trust_state, mode, warning_fragment
):
    root = tmp_path / trust_state
    root.mkdir()
    _write_skill(root, f"---\nname: {trust_state}\n---\n# Skill\n")

    record = load_skill(root, trust_state=trust_state)
    governance = record.metadata["governance"]

    assert governance["trust_state"] == trust_state
    assert governance["mode"] == mode
    if warning_fragment is None:
        assert governance["warnings"] == []
    else:
        assert any(warning_fragment in warning for warning in governance["warnings"])


def test_load_skill_without_frontmatter_uses_directory_name(tmp_path):
    root = tmp_path / "simple-skill"
    root.mkdir()
    _write_skill(root, "# Simple\n\nBody\n")

    record = load_skill(root)

    assert record.title == "simple-skill"
    assert record.category == "skill"
    assert record.tags == []
    assert record.metadata["skill"]["description"] == ""


def test_load_skill_from_direct_skill_md_path(tmp_path):
    root = tmp_path / "direct-skill"
    root.mkdir()
    _write_skill(root, "---\nname: direct-skill\n---\n# Direct\n")

    record = load_skill(root / "SKILL.md")

    assert record.title == "direct-skill"
    assert record.source_path == str((root / "SKILL.md").resolve())


def test_memflow_skill_api_add_search_get_list_and_sync(tmp_path):
    root = tmp_path / "commit-craft"
    root.mkdir()
    source = root / "SKILL.md"
    original = _write_skill(
        root,
        "---\n"
        "name: commit-craft\n"
        "description: Split commits.\n"
        "tags: [git]\n"
        "aliases: [patch series]\n"
        "---\n"
        "# Commit Craft\n\n"
        "Keep commits reviewable.\n",
    )
    manager = MemFlow(store=FakeSkillStore(), use_env=False)

    added = manager.add_skill(root, user_id="alice", trust_state="trusted")

    assert source.read_text(encoding="utf-8") == original
    assert added["event"] == "ADD_SKILL"
    assert added["kind"] == "skill"
    assert added["sha256"] == hashlib.sha256(original.encode()).hexdigest()
    assert added["governance"] == {
        "trust_state": "trusted",
        "mode": "instruction",
        "warnings": [],
    }
    assert added["source_path"] == str(source.resolve())
    assert added["root_path"] == str(root.resolve())
    listed = manager.list_skills(user_id="alice", trust_state="trusted")
    assert [record.id for record in listed] == [added["id"]]
    manager.store.search_results = [SearchResult(listed[0], 0.8)]
    assert (
        manager.search_skills("patch series", user_id="alice")[0].skill.id
        == (added["id"])
    )
    assert manager.get_skill("commit-craft").id == added["id"]
    assert manager.get_skill(added["id"], include_content=False).content == ""

    created_at = listed[0].created_at
    initial_updated_at = listed[0].updated_at
    initial_indexed_at = listed[0].metadata["index"]["indexed_at"]

    unchanged = manager.sync_skill(added["id"])
    unchanged_record = manager.get_skill(added["id"])

    assert unchanged["event"] == "NOOP_SYNC_SKILL"
    assert unchanged["status"] == "noop"
    assert unchanged["reason"] == "bundle_unchanged"
    assert unchanged["sha256"] == added["sha256"]
    assert unchanged_record.updated_at == initial_updated_at
    assert unchanged_record.metadata["index"]["indexed_at"] == initial_indexed_at

    updated = original + "\nNew sync content.\n"
    source.write_text(updated, encoding="utf-8")
    synced = manager.sync_skill(added["id"])
    refreshed = manager.get_skill(added["id"])

    assert synced["event"] == "SYNC_SKILL"
    assert synced["sha256"] == hashlib.sha256(updated.encode()).hexdigest()
    assert refreshed.created_at == created_at
    assert refreshed.content == updated
    assert source.read_text(encoding="utf-8") == updated


def test_sync_skill_missing_source_returns_stale_without_reindexing(tmp_path):
    root = tmp_path / "missing-source"
    root.mkdir()
    source = root / "SKILL.md"
    original = _write_skill(
        root,
        "---\nname: missing-source\n---\n# Missing Source\n\nKeep snapshot.\n",
    )
    manager = MemFlow(store=FakeSkillStore(), use_env=False)
    added = manager.add_skill(root, user_id="alice", trust_state="trusted")
    before = manager.get_skill(added["id"])
    source.unlink()

    result = manager.sync_skill(source)
    stale = manager.get_skill(added["id"])

    assert result["event"] == "STALE_SYNC_SKILL"
    assert result["status"] == "stale"
    assert result["metadata_updated"] is True
    assert "missing" in result["warning"]
    assert stale.content == original
    assert stale.created_at == before.created_at
    assert stale.updated_at == before.updated_at
    assert (
        stale.metadata["index"]["indexed_at"] == before.metadata["index"]["indexed_at"]
    )
    assert (
        stale.metadata["skill"]["sha256"]
        == hashlib.sha256(original.encode()).hexdigest()
    )
    assert stale.metadata["skill"]["stale"] is True
    assert any(
        "missing" in warning for warning in stale.metadata["governance"]["warnings"]
    )

    source.write_text(original, encoding="utf-8")
    restored = manager.sync_skill(added["id"])
    restored_record = manager.get_skill(added["id"])

    assert restored["event"] == "SYNC_SKILL"
    assert "stale" not in restored_record.metadata["skill"]


def test_path_sync_fetches_full_record_before_stale_write(tmp_path):
    from dataclasses import replace

    from memflow.store import _validate_skill_input

    class ProjectingStore(FakeSkillStore):
        def list(self, user_id=None):
            return [
                replace(record, bundle=None, bundle_loaded=False)
                for record in super().list(user_id)
            ]

        def add(self, record):
            _validate_skill_input(record)
            return super().add(record)

    root = tmp_path / "skill"
    root.mkdir()
    source = root / "SKILL.md"
    source.write_text("# Skill")
    (root / "resource").write_bytes(b"preserved")
    manager = MemFlow(store=ProjectingStore(), use_env=False)
    added = manager.add_skill(root)
    before = manager.store.get(added["id"]).bundle
    source.unlink()
    assert manager.sync_skill(root)["status"] == "stale"
    assert manager.store.get(added["id"]).bundle == before


@pytest.mark.parametrize("missing_path", [False, True])
def test_stale_sync_preserves_concurrent_replacement(tmp_path, missing_path):
    from copy import deepcopy

    class InterleavingStore(FakeSkillStore):
        newer = None

        def get(self, skill_id):
            snapshot = deepcopy(super().get(skill_id))
            if self.newer is not None and snapshot is not None:
                super().add(self.newer)
                self.newer = None
            return snapshot

    source = tmp_path / "SKILL.md"
    source.write_text("# V1")
    (tmp_path / "resource").write_bytes(b"V1")
    v1 = load_skill(tmp_path)
    source.write_text("# V2")
    (tmp_path / "resource").write_bytes(b"V2")
    v2 = load_skill(tmp_path)
    v2.id = v1.id
    v2.metadata["governance"]["trust_state"] = "blocked"
    v2.metadata["skill"]["concurrent_field"] = "preserve"
    v2.metadata["other"] = {"concurrent": True}
    source.unlink()
    if missing_path:
        v1.source_path = None
    store = InterleavingStore()
    store.add(v1)
    store.newer = v2
    manager = MemFlow(store=store, use_env=False)
    assert manager.sync_skill(v1.id)["status"] == "stale"
    current = store.get(v1.id)
    assert current.bundle == v2.bundle
    assert current.content == v2.content
    assert current.metadata["governance"]["trust_state"] == "blocked"
    assert current.metadata["skill"]["concurrent_field"] == "preserve"
    assert current.metadata["other"] == {"concurrent": True}
    assert current.metadata["skill"]["stale"] is True


@pytest.mark.parametrize(
    "change", ["add", "modify", "delete", "executable", "mkdir", "rmdir"]
)
def test_sync_detects_resource_only_changes(tmp_path, change):
    (tmp_path / "SKILL.md").write_bytes(b"# Unchanged\r\n")
    resource = tmp_path / "resource"
    resource.write_bytes(b"original")
    (tmp_path / "empty").mkdir()
    manager = MemFlow(store=FakeSkillStore(), use_env=False)
    added = manager.add_skill(tmp_path, user_id="author", trust_state="trusted")
    before = manager.store.get(added["id"])
    if change == "add":
        (tmp_path / "new").write_bytes(b"new")
    elif change == "modify":
        resource.write_bytes(b"modified")
    elif change == "delete":
        resource.unlink()
    elif change == "executable":
        resource.chmod(0o755)
    elif change == "mkdir":
        (tmp_path / "new-dir").mkdir()
    else:
        (tmp_path / "empty").rmdir()
    result = manager.sync_skill(added["id"])
    after = manager.store.get(added["id"])
    assert result["event"] == "SYNC_SKILL"
    assert result["bundle_digest"] != added["bundle_digest"]
    assert after.content == before.content
    assert after.created_at == before.created_at
    assert after.user_id == "author"
    assert after.metadata["governance"] == before.metadata["governance"]
    assert manager.sync_skill(added["id"])["status"] == "noop"


def test_sync_collection_and_write_failures_preserve_stored_bundle(
    tmp_path, monkeypatch
):
    from memflow.bundles import BundleLimits

    (tmp_path / "SKILL.md").write_text("# Skill")
    manager = MemFlow(store=FakeSkillStore(), use_env=False)
    added = manager.add_skill(tmp_path)
    before = manager.store.get(added["id"])
    (tmp_path / "too-large").write_bytes(b"0123456789")
    manager.bundle_limits = BundleLimits(8, 1000)
    with pytest.raises(ValueError, match="max_bytes"):
        manager.sync_skill(added["id"])
    assert manager.store.get(added["id"]) is before
    manager.bundle_limits = BundleLimits()
    monkeypatch.setattr(
        manager.store,
        "add",
        lambda record: (_ for _ in ()).throw(TimeoutError("unknown remote outcome")),
    )
    with pytest.raises(TimeoutError):
        manager.sync_skill(added["id"])
    assert manager.store.get(added["id"]) is before


def test_noop_sync_does_not_write(tmp_path, monkeypatch):
    (tmp_path / "SKILL.md").write_text("# Skill")
    manager = MemFlow(store=FakeSkillStore(), use_env=False)
    added = manager.add_skill(tmp_path)

    def unexpected(record):
        pytest.fail("Unchanged bundle must not be saved")

    monkeypatch.setattr(manager.store, "add", unexpected)
    assert manager.sync_skill(added["id"])["status"] == "noop"


@pytest.mark.parametrize(
    "bundle",
    [
        {},
        [],
        "broken",
        {"digest": None},
        {"digest": 1},
        {"digest": "bad"},
        {"digest": "g" * 64},
    ],
)
@pytest.mark.parametrize("source_state", ["present", "missing", "unknown"])
def test_sync_rejects_invalid_digest_before_any_update(
    tmp_path, monkeypatch, bundle, source_state
):
    source = tmp_path / "SKILL.md"
    source.write_text("# Skill")
    manager = MemFlow(store=FakeSkillStore(), use_env=False)
    added = manager.add_skill(tmp_path)
    record = manager.store.get(added["id"])
    record.bundle = bundle
    if source_state == "missing":
        source.unlink()
    elif source_state == "unknown":
        record.source_path = None

    def unexpected(*args):
        pytest.fail("An invalid stored digest must fail before any update")

    monkeypatch.setattr(manager.store, "add", unexpected)
    monkeypatch.setattr(manager.store, "mark_skill_stale", unexpected)
    with pytest.raises(ValueError, match="Invalid skill bundle digest; re-register"):
        manager.sync_skill(added["id"])
    assert manager.store.get(added["id"]) is record


@pytest.mark.parametrize("direct_file", [False, True])
def test_path_sync_rejects_skill_link_without_updating_its_target(
    tmp_path, direct_file
):
    manager = MemFlow(store=FakeSkillStore(), use_env=False)
    roots = [tmp_path / "a", tmp_path / "b"]
    ids = []
    for root in roots:
        root.mkdir()
        (root / "SKILL.md").write_text("# Skill")
        (root / "data").write_text("old")
        ids.append(manager.add_skill(root)["id"])
    before = [manager.store.get(identifier) for identifier in ids]
    (roots[0] / "SKILL.md").unlink()
    (roots[0] / "SKILL.md").symlink_to(roots[1] / "SKILL.md")
    (roots[1] / "data").write_text("new")
    with pytest.raises(ValueError, match="symlink"):
        manager.sync_skill(roots[0] / "SKILL.md" if direct_file else roots[0])
    assert [manager.store.get(identifier) for identifier in ids] == before
