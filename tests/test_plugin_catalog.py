# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Catalog ownership, shared Git scope, and interrupted per-key transactions."""

import concurrent.futures
import json
import os
import subprocess

import pytest

from memflow import plugin_catalog as catalog


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def read_json(path):
    return json.loads(path.read_text())


def skill(root, name):
    directory = root / ".claude/skills" / name
    directory.mkdir(parents=True)
    (directory / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Test\n---\nBody\n"
    )


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "config"))
    skill(root, "review")
    skill(root, "user-owned")
    write_json(
        root / ".claude/settings.local.json",
        {
            "disableBundledSkills": False,
            "skillOverrides": {"user-owned": "on"},
            "permissions": {"allow": ["Read"]},
        },
    )
    return root


def test_status_is_read_only_and_default_visibility_is_visible(project):
    settings = project / ".claude/settings.local.json"
    before = settings.read_bytes()
    result = catalog.catalog_status(project)
    assert result["scope"] == "directory"
    assert result["restoration"] == "unavailable"
    assert result["settings_path"] == str(settings)
    assert catalog.native_catalog_mode(project) == "visible"
    assert settings.read_bytes() == before
    assert not (project / ".memflow").exists()


def test_modes_restore_baselines_and_preserve_user_keys(project):
    settings = project / ".claude/settings.local.json"
    baseline = read_json(settings)
    minimized = catalog.change_catalog(project, mode="minimize", scope="directory")
    assert minimized["conflicts"] == ["skill:user-owned"]
    assert read_json(settings)["skillOverrides"]["review"] == "user-invocable-only"
    assert catalog.native_catalog_mode(project) == "hidden_or_minimized"
    assert (
        catalog.change_catalog(project, mode="minimize", scope="directory")["changed"]
        is False
    )
    catalog.change_catalog(project, mode="disable", scope="directory")
    assert catalog.native_catalog_mode(project) == "disabled"
    assert read_json(settings)["disableBundledSkills"] is True
    catalog.change_catalog(project, mode="restore", scope="directory")
    assert read_json(settings) == baseline
    assert catalog.native_catalog_mode(project) == "visible"
    assert (project / ".memflow/claude-catalog-state.json").is_file()


@pytest.mark.parametrize("key", ["bundled", "skill:review"])
def test_external_changes_are_preserved_for_every_owned_key(project, key):
    catalog.change_catalog(project, mode="minimize", scope="directory")
    settings = project / ".claude/settings.local.json"
    changed = read_json(settings)
    if key == "bundled":
        del changed["disableBundledSkills"]  # Neither baseline False nor applied True.
    else:
        changed["skillOverrides"]["review"] = "on"
    write_json(settings, changed)
    result = catalog.change_catalog(project, mode="disable", scope="directory")
    assert key in result["conflicts"]
    assert catalog._value(read_json(settings), key) == catalog._value(changed, key)
    restored = catalog.change_catalog(project, mode="restore", scope="directory")
    assert restored["restoration"] == "incomplete"
    assert key in restored["conflicts"]
    assert catalog._value(read_json(settings), key) == catalog._value(changed, key)


@pytest.mark.parametrize("bundled_baseline", [None, False])
@pytest.mark.parametrize("manually_restored", ["skill", "bundled", "both"])
def test_restore_releases_manually_restored_keys(
    project, monkeypatch, bundled_baseline, manually_restored
):
    settings = project / ".claude/settings.local.json"
    baseline = read_json(settings)
    if bundled_baseline is None:
        del baseline["disableBundledSkills"]
    write_json(settings, baseline)
    catalog.change_catalog(project, mode="minimize", scope="directory")
    manual = read_json(settings)
    if manually_restored in {"skill", "both"}:
        del manual["skillOverrides"]["review"]
    if manually_restored in {"bundled", "both"}:
        if bundled_baseline is None:
            del manual["disableBundledSkills"]
        else:
            manual["disableBundledSkills"] = bundled_baseline
    write_json(settings, manual)
    journal = project / ".memflow/claude-catalog-state.json"
    before = (settings.read_bytes(), journal.read_bytes())
    status = catalog.catalog_status(project)
    assert status["owned_keys"] == ["bundled", "skill:review"]
    assert (settings.read_bytes(), journal.read_bytes()) == before
    writes = []
    real_write = catalog._write_json

    def record_write(path, value):
        writes.append(path)
        real_write(path, value)

    monkeypatch.setattr(catalog, "_write_json", record_write)
    restored = catalog.change_catalog(project, mode="restore", scope="directory")
    assert restored["changed"] is (manually_restored != "both")
    assert (
        restored["owned_keys"]
        == restored["pending_keys"]
        == restored["conflicts"]
        == []
    )
    assert restored["restoration"] == "available"
    assert read_json(settings) == baseline
    if manually_restored == "both":
        assert settings not in writes
        assert settings.read_bytes() == before[0]
    writes.clear()
    repeated = catalog.change_catalog(project, mode="restore", scope="directory")
    assert repeated["changed"] is False
    assert repeated["owned_keys"] == repeated["conflicts"] == []
    assert settings not in writes
    assert catalog.native_catalog_mode(project) == "visible"
    state = read_json(journal)
    assert state["owned"] == state["pending"] == {}


def test_manual_baseline_does_not_discard_unresolved_pending(project, monkeypatch):
    settings = project / ".claude/settings.local.json"
    baseline = read_json(settings)
    catalog.change_catalog(project, mode="minimize", scope="directory")
    real_write = catalog._write_json

    def interrupt_after_intent(path, value):
        real_write(path, value)
        raise OSError("interrupted before settings write")

    with monkeypatch.context() as patch:
        patch.setattr(catalog, "_write_json", interrupt_after_intent)
        with pytest.raises(OSError):
            catalog.change_catalog(project, mode="disable", scope="directory")
    write_json(settings, baseline)
    before = settings.read_bytes()
    result = catalog.change_catalog(project, mode="restore", scope="directory")
    assert result["restoration"] == "incomplete"
    assert (
        result["owned_keys"]
        == result["pending_keys"]
        == result["conflicts"]
        == ["skill:review"]
    )
    assert settings.read_bytes() == before


@pytest.mark.parametrize("mode", ["minimize", "disable", "restore"])
@pytest.mark.parametrize("scope", [None, "repository", "worktree"])
def test_wrong_or_absent_scope_refuses_writes(project, mode, scope):
    before = (project / ".claude/settings.local.json").read_bytes()
    with pytest.raises(catalog.CatalogError):
        catalog.change_catalog(project, mode=mode, scope=scope)
    assert (project / ".claude/settings.local.json").read_bytes() == before
    assert not (project / ".memflow").exists()


@pytest.mark.parametrize(
    "value",
    [
        "{",
        "[]",
        '{"skillOverrides": []}',
        '{"skillOverrides": {"a": false}}',
        '{"disableBundledSkills": "false"}',
    ],
)
def test_invalid_settings_are_never_replaced(project, value):
    settings = project / ".claude/settings.local.json"
    settings.write_text(value)
    with pytest.raises(catalog.CatalogError):
        catalog.change_catalog(project, mode="minimize", scope="directory")
    assert settings.read_text() == value


@pytest.mark.parametrize("damage", ["missing", "malformed", "version", "target"])
def test_restore_refuses_unavailable_or_invalid_ownership_evidence(project, damage):
    catalog.change_catalog(project, mode="minimize", scope="directory")
    settings = project / ".claude/settings.local.json"
    before = settings.read_bytes()
    journal = project / ".memflow/claude-catalog-state.json"
    if damage == "missing":
        journal.unlink()
    elif damage == "malformed":
        journal.write_text("{")
    else:
        state = read_json(journal)
        state["schema" if damage == "version" else "target"] = "wrong"
        write_json(journal, state)
    with pytest.raises(catalog.CatalogError) as caught:
        catalog.change_catalog(project, mode="restore", scope="directory")
    assert settings.read_bytes() == before
    if damage in {"version", "target"}:
        message = str(caught.value)
        assert ("unsupported version" in message) is (damage == "version")
        assert ("different settings file" in message) is (damage == "target")
        assert "manually" in message
        status = catalog.catalog_status(project)
        assert status["restoration"] == "unavailable"
        assert status["message"] == message


def test_moved_project_reports_journal_mismatch_without_retargeting(project):
    catalog.change_catalog(project, mode="minimize", scope="directory")
    moved = project.with_name("moved-project")
    project.rename(moved)
    settings = moved / ".claude/settings.local.json"
    journal = moved / ".memflow/claude-catalog-state.json"
    before = (settings.read_bytes(), journal.read_bytes())
    with pytest.raises(catalog.CatalogError, match="may have moved") as caught:
        catalog.change_catalog(moved, mode="restore", scope="directory")
    status = catalog.catalog_status(moved)
    assert status["message"] == str(caught.value)
    assert status["restoration"] == "unavailable"
    assert str(project) not in status["message"]
    assert (settings.read_bytes(), journal.read_bytes()) == before


@pytest.mark.parametrize("mode", ["minimize", "disable", "restore"])
@pytest.mark.parametrize("interrupt_after", [1, 2, 3])
def test_interrupted_writes_recover_original_per_key_baselines(
    project, monkeypatch, mode, interrupt_after
):
    settings = project / ".claude/settings.local.json"
    original = read_json(settings)
    if mode != "minimize":
        catalog.change_catalog(project, mode="minimize", scope="directory")
    real_write = catalog._write_json
    writes = 0

    def interrupted(path, value):
        nonlocal writes
        real_write(path, value)
        writes += 1
        if writes == interrupt_after:
            raise OSError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(catalog, "_write_json", interrupted)
        with pytest.raises(OSError):
            catalog.change_catalog(project, mode=mode, scope="directory")
    catalog.change_catalog(project, mode=mode, scope="directory")
    catalog.change_catalog(project, mode="restore", scope="directory")
    assert read_json(settings) == original
    state = read_json(project / ".memflow/claude-catalog-state.json")
    assert state["owned"] == state["pending"] == {}


def test_stale_read_abort_does_not_claim_unapplied_intent(project, monkeypatch):
    settings = project / ".claude/settings.local.json"
    real_write = catalog._write_json

    def changed_during_journal(path, value):
        real_write(path, value)
        if path.name == "claude-catalog-state.json" and value["pending"]:
            external = read_json(settings)
            external["skillOverrides"]["review"] = "user-invocable-only"
            write_json(settings, external)

    monkeypatch.setattr(catalog, "_write_json", changed_during_journal)
    with pytest.raises(catalog.CatalogError, match="externally"):
        catalog.change_catalog(project, mode="minimize", scope="directory")
    state = read_json(project / ".memflow/claude-catalog-state.json")
    assert state["pending"] == state["owned"] == {}
    assert read_json(settings)["skillOverrides"]["review"] == "user-invocable-only"


def test_settings_deleted_during_restore_are_not_recreated(project, monkeypatch):
    catalog.change_catalog(project, mode="minimize", scope="directory")
    settings = project / ".claude/settings.local.json"
    real_write = catalog._write_json

    def delete_before_replacement(path, value):
        if path == settings:
            settings.unlink()
            raise OSError("settings deleted")
        real_write(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(catalog, "_write_json", delete_before_replacement)
        with pytest.raises(OSError):
            catalog.change_catalog(project, mode="restore", scope="directory")
    result = catalog.change_catalog(project, mode="restore", scope="directory")
    assert not settings.exists()
    assert "bundled" in result["pending_keys"]
    assert result["restoration"] == "incomplete"


def test_pending_mixed_outcomes_preserve_conflicts(project, monkeypatch):
    real_write = catalog._write_json

    def pending_only(path, value):
        real_write(path, value)
        raise OSError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(catalog, "_write_json", pending_only)
        with pytest.raises(OSError):
            catalog.change_catalog(project, mode="minimize", scope="directory")
    settings = project / ".claude/settings.local.json"
    changed = read_json(settings)
    changed["skillOverrides"]["review"] = "off"  # Neither before nor after.
    changed["disableBundledSkills"] = True  # The pending bundled write applied.
    write_json(settings, changed)
    result = catalog.change_catalog(project, mode="restore", scope="directory")
    assert read_json(settings)["disableBundledSkills"] is False
    assert read_json(settings)["skillOverrides"]["review"] == "off"
    assert result["pending_keys"] == ["skill:review"]


@pytest.mark.parametrize(
    "relative", [".claude", ".memflow", ".claude/settings.local.json"]
)
def test_symlinked_layouts_are_read_only(project, tmp_path, relative):
    path = project / relative
    if path.exists():
        moved = tmp_path / "original"
        path.rename(moved)
    else:
        moved = tmp_path / "original"
        moved.mkdir()
    path.symlink_to(moved)
    assert catalog.catalog_status(project)["supported"] is False
    with pytest.raises(catalog.CatalogError, match="Symlinked"):
        catalog.change_catalog(project, mode="minimize", scope="directory")


@pytest.mark.parametrize("repeated", [False, True])
def test_journal_parent_replaced_during_discovery_refuses_external_write(
    project, tmp_path, monkeypatch, repeated
):
    if repeated:
        catalog.change_catalog(project, mode="minimize", scope="directory")
    settings = project / ".claude/settings.local.json"
    before = settings.read_bytes()
    external = tmp_path / "external"
    external.mkdir()
    real_discovery = catalog._discovery

    def replaced(target):
        result = real_discovery(target)
        target.journal.parent.rename(project / "retained-state")
        target.journal.parent.symlink_to(external, target_is_directory=True)
        return result

    monkeypatch.setattr(catalog, "_discovery", replaced)
    with pytest.raises(catalog.CatalogError, match="Symlinked"):
        catalog.change_catalog(project, mode="minimize", scope="directory")
    assert list(external.iterdir()) == []
    assert settings.read_bytes() == before


@pytest.mark.parametrize("phase", ["rollback", "commit"])
def test_journal_parent_replaced_after_pending_refuses_external_write(
    project, tmp_path, monkeypatch, phase
):
    settings = project / ".claude/settings.local.json"
    external = tmp_path / "external"
    external.mkdir()
    real_bytes = catalog._bytes
    real_write = catalog._write_json
    pending_written = False

    def replace_parent():
        state = project / ".memflow"
        state.rename(project / "retained-state")
        state.symlink_to(external, target_is_directory=True)

    def read_after_pending(path):
        value = real_bytes(path)
        if phase == "rollback" and path == settings and pending_written:
            # Swap after the settings recheck, before the rollback journal write.
            replace_parent()
            return b"{}"
        return value

    def write_and_replace(path, value):
        nonlocal pending_written
        real_write(path, value)
        if path.name == "claude-catalog-state.json":
            pending_written = True
        elif phase == "commit" and path == settings:
            replace_parent()

    monkeypatch.setattr(catalog, "_bytes", read_after_pending)
    monkeypatch.setattr(catalog, "_write_json", write_and_replace)
    with pytest.raises(catalog.CatalogError, match="Symlinked"):
        catalog.change_catalog(project, mode="minimize", scope="directory")
    assert list(external.iterdir()) == []
    assert read_json(project / "retained-state/claude-catalog-state.json")["pending"]


def test_missing_git_refuses_directory_scope_without_writes(project, monkeypatch):
    monkeypatch.setenv("PATH", "")
    before = (project / ".claude/settings.local.json").read_bytes()
    with pytest.raises(catalog.CatalogError, match="Git is required"):
        catalog.change_catalog(project, mode="minimize", scope="directory")
    assert (project / ".claude/settings.local.json").read_bytes() == before
    assert not (project / ".memflow").exists()


def test_dubious_git_ownership_refuses_directory_fallback(project, monkeypatch):
    monkeypatch.setattr(
        catalog,
        "_git",
        lambda *args: subprocess.CompletedProcess(
            [],
            128,
            "",
            "fatal: detected dubious ownership in repository at private-path",
        ),
    )
    with pytest.raises(catalog.CatalogError, match="safe.directory") as caught:
        catalog.change_catalog(project, mode="minimize", scope="directory")
    assert "private-path" not in str(caught.value)
    assert not (project / ".memflow").exists()


def git(root, *args):
    return subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", "-C", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
        env={
            key: value
            for key, value in os.environ.items()
            if not key.startswith("GIT_")
        },
    ).stdout


def without_worktree_z(monkeypatch):
    real_git = catalog._git

    def old_git(project, *args):
        if args == ("worktree", "list", "--porcelain", "-z"):
            return subprocess.CompletedProcess(
                [], 129, "", "error: unknown switch `z'\n"
            )
        return real_git(project, *args)

    monkeypatch.setattr(catalog, "_git", old_git)


@pytest.mark.parametrize("legacy", [False, True])
def test_main_and_linked_worktrees_share_target_lock_and_journal(
    project, tmp_path, monkeypatch, legacy
):
    if legacy:
        without_worktree_z(monkeypatch)
    project = project.rename(tmp_path / "main 한글 'quoted' \\ path")
    git(project, "init")
    git(
        project,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.test",
        "commit",
        "--allow-empty",
        "-m",
        "initial",
    )
    linked = tmp_path / "linked checkout"
    git(project, "worktree", "add", "-b", "linked", str(linked))
    skill(linked, "linked-skill")
    main_target = catalog.resolve_target(project, "repository")
    linked_target = catalog.resolve_target(linked, "repository")
    assert main_target.settings == linked_target.settings
    assert main_target.journal == linked_target.journal
    assert main_target.lock == linked_target.lock
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(
                catalog.change_catalog, root, mode="minimize", scope="repository"
            )
            for root in (project, linked)
        ]
        for future in futures:
            assert future.result()["scope"] == "repository"
    settings = read_json(main_target.settings)
    assert settings["skillOverrides"]["review"] == "user-invocable-only"
    assert settings["skillOverrides"]["linked-skill"] == "user-invocable-only"
    assert not (linked / ".memflow").exists()
    catalog.change_catalog(linked, mode="restore", scope="repository")
    assert read_json(main_target.settings)["skillOverrides"] == {"user-owned": "on"}


@pytest.mark.parametrize(
    "prefix_kind", ["directory", "repository", "linked", "gitfile"]
)
def test_legacy_output_cannot_select_a_truncated_checkout(
    project, tmp_path, monkeypatch, prefix_kind
):
    project = project.rename(tmp_path / "main\nactual")
    git(project, "init")
    prefix = tmp_path / "main"
    if prefix_kind == "linked":
        git(
            project,
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.test",
            "commit",
            "--allow-empty",
            "-m",
            "initial",
        )
        git(project, "worktree", "add", "-b", "linked", str(prefix))
    else:
        prefix.mkdir()
        if prefix_kind == "repository":
            git(prefix, "init")
        elif prefix_kind == "gitfile":
            (prefix / ".git").write_text(f"gitdir: {project}/.git\n")
    without_worktree_z(monkeypatch)
    settings = project / ".claude/settings.local.json"
    before = settings.read_bytes()
    assert catalog.catalog_status(project)["supported"] is False
    for mode in ("minimize", "disable", "restore"):
        with pytest.raises(catalog.CatalogError, match="Legacy Git output"):
            catalog.change_catalog(project, mode=mode, scope="repository")
    assert settings.read_bytes() == before
    assert not (project / ".memflow").exists()
    assert not (prefix / ".memflow").exists()
    assert not (prefix / ".claude/settings.local.json").exists()


def test_nul_output_preserves_line_breaks_in_checkout_paths(project, tmp_path):
    project = project.rename(tmp_path / "main\ncheckout\n")
    git(project, "init")
    if catalog._git(project, "worktree", "list", "--porcelain", "-z").returncode:
        pytest.skip("Git does not support NUL-delimited worktree output")
    target = catalog.resolve_target(project)
    assert target.root == target.checkout == project
    baseline = read_json(target.settings)
    catalog.change_catalog(project, mode="minimize", scope="repository")
    catalog.change_catalog(project, mode="restore", scope="repository")
    assert read_json(target.settings) == baseline


@pytest.mark.parametrize(
    "code,error", [(128, "fatal: cannot read config"), (129, "unknown switch `x'")]
)
def test_worktree_errors_do_not_trigger_legacy_fallback(
    project, monkeypatch, code, error
):
    git(project, "init")
    real_git = catalog._git
    calls = []

    def failing(project, *args):
        calls.append(args)
        if args[:2] == ("worktree", "list"):
            return subprocess.CompletedProcess([], code, "", error)
        return real_git(project, *args)

    monkeypatch.setattr(catalog, "_git", failing)
    assert catalog.catalog_status(project)["supported"] is False
    assert ("worktree", "list", "--porcelain") not in calls
    assert not (project / ".memflow").exists()


def test_discovery_respects_effective_claude_config_directory(
    project, tmp_path, monkeypatch
):
    user = tmp_path / "custom-config"
    user_skill = user / "skills/user-skill"
    user_skill.mkdir(parents=True)
    (user_skill / "SKILL.md").write_text(
        "---\nname: user-skill\ndescription: Test\n---\n"
    )
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(user))
    result = catalog.change_catalog(project, mode="minimize", scope="directory")
    assert result["discovery_roots"]["user"] == str(user / "skills")
    assert "user-skill" in result["discovered_skills"]


@pytest.mark.parametrize("linked_worktree", [False, True])
def test_relative_config_directory_uses_session_start_path(
    project, tmp_path, monkeypatch, linked_worktree
):
    git(project, "init")
    checkout = project
    if linked_worktree:
        git(
            project,
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.test",
            "commit",
            "--allow-empty",
            "-m",
            "initial",
        )
        checkout = tmp_path / "linked"
        git(project, "worktree", "add", "-b", "linked", str(checkout))
    launch = checkout / "subdir"
    for root, name in ((launch, "launch-only"), (checkout, "checkout-only")):
        directory = root / "relative-config/skills" / name
        directory.mkdir(parents=True)
        (directory / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Test\n---\n"
        )
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "relative-config")
    settings = project / ".claude/settings.local.json"
    baseline = read_json(settings)
    status = catalog.catalog_status(launch)
    minimized = catalog.change_catalog(launch, mode="minimize", scope="repository")
    for result in (status, minimized):
        assert result["discovery_roots"]["user"] == str(
            launch / "relative-config/skills"
        )
        assert "launch-only" in result["discovered_skills"]
        assert "checkout-only" not in result["discovered_skills"]
        assert result["settings_path"] == str(settings)
    assert read_json(settings)["skillOverrides"]["launch-only"] == "user-invocable-only"
    catalog.change_catalog(launch, mode="restore", scope="repository")
    assert read_json(settings) == baseline


def test_home_root_refuses_mutations(project, monkeypatch):
    monkeypatch.setenv("HOME", str(project))
    with pytest.raises(catalog.CatalogError, match="Home-root"):
        catalog.change_catalog(project, mode="minimize", scope="directory")


def test_bare_repository_is_unsupported(tmp_path):
    git(tmp_path, "init", "--bare")
    assert catalog.catalog_status(tmp_path)["supported"] is False


def test_retained_journal_restores_after_plugin_data_removal(project, tmp_path):
    baseline = read_json(project / ".claude/settings.local.json")
    catalog.change_catalog(project, mode="disable", scope="directory")
    # The only recovery source is outside plugin data; no plugin files are read.
    assert not (tmp_path / "plugin-data").exists()
    catalog.change_catalog(project, mode="restore", scope="directory")
    assert read_json(project / ".claude/settings.local.json") == baseline
