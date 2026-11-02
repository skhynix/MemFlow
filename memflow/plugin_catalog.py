# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Explicit native catalog changes with per-key ownership and crash recovery.

The advisory lock coordinates MemFlow writers. A final byte comparison detects
most external edits, but cannot eliminate the check/replace race or distinguish
an external writer that installs exactly the same value as a pending change.
"""

from __future__ import annotations

import copy
import fcntl
import json
import os
import stat
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from memflow.claude_catalog import discover_claude_skills

SCHEMA = "memflow.plugin_catalog.v1"
ABSENT = {"present": False}


class CatalogError(ValueError):
    pass


@dataclass(frozen=True)
class CatalogTarget:
    project: Path
    checkout: Path
    root: Path
    scope: str

    @property
    def settings(self) -> Path:
        return self.root / ".claude/settings.local.json"

    @property
    def journal(self) -> Path:
        return self.root / ".memflow/claude-catalog-state.json"

    @property
    def lock(self) -> Path:
        return self.root / ".memflow/claude-catalog.lock"


def _git(project: Path, *args: str) -> subprocess.CompletedProcess:
    env = {
        key: value for key, value in os.environ.items() if not key.startswith("GIT_")
    }
    env["LC_ALL"] = "C"
    try:
        return subprocess.run(
            ["git", "-C", str(project), *args],
            capture_output=True,
            text=True,
            timeout=2,
            env=env,
        )
    except FileNotFoundError:
        raise CatalogError(
            "Git is required to verify catalog scope, including directory scope. "
            "Install Git and make it available on Claude's PATH."
        ) from None
    except subprocess.TimeoutExpired:
        raise CatalogError(
            "Git scope verification timed out; retry the operation."
        ) from None
    except OSError:
        raise CatalogError("Git settings scope could not be verified.") from None


def _ordinary_path(path: Path, root: Path) -> None:
    """Validate every existing component without following settings symlinks."""
    st = root.lstat()
    if root.is_symlink() or st.st_uid != os.getuid() or not stat.S_ISDIR(st.st_mode):
        raise CatalogError("Settings root must be an owned ordinary directory.")
    relative = path.relative_to(root)
    current = root
    for part in relative.parts:
        current /= part
        try:
            st = current.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(st.st_mode) or st.st_uid != os.getuid():
            raise CatalogError(
                "Symlinked or unowned settings/state paths are unsupported."
            )
        expected = stat.S_ISREG if current == path else stat.S_ISDIR
        if not expected(st.st_mode):
            raise CatalogError(
                "Settings/state paths must use ordinary files and directories."
            )


def _main_checkout(project: Path) -> Path:
    worktrees = _git(project, "worktree", "list", "--porcelain", "-z")
    legacy = worktrees.returncode == 129 and "unknown switch `z'" in worktrees.stderr
    if legacy:
        worktrees = _git(project, "worktree", "list", "--porcelain")
        first = worktrees.stdout.split("\n\n", 1)[0].split("\n")
    else:
        first = worktrees.stdout.split("\0\0", 1)[0].split("\0")
    if worktrees.returncode or not first[0].startswith("worktree ") or "bare" in first:
        raise CatalogError("Main checkout could not be verified.")
    main = Path(first[0][len("worktree ") :])
    if not main.is_absolute() or not main.is_dir():
        raise CatalogError("Main checkout is unavailable.")
    if legacy:
        # Older Git emits raw newlines in paths. A truncated first line can name
        # an existing directory, even another worktree of the same repository.
        common = _git(
            project, "rev-parse", "--path-format=absolute", "--git-common-dir"
        )
        git_dir = _git(main, "rev-parse", "--absolute-git-dir")
        top = _git(main, "rev-parse", "--show-toplevel")
        if (
            common.returncode
            or git_dir.returncode
            or top.returncode
            or "\n" in common.stdout.removesuffix("\n")
            or git_dir.stdout != common.stdout
            or top.stdout != str(main) + "\n"
        ):
            raise CatalogError(
                "Legacy Git output could not verify the main checkout. "
                "Git 2.36 or newer supports paths containing line breaks."
            )
    return main


def resolve_target(project: Path, scope: str | None = None) -> CatalogTarget:
    project = project.resolve(strict=True)
    probe = _git(project, "rev-parse", "--is-bare-repository")
    if probe.returncode:
        if "detected dubious ownership" in probe.stderr:
            raise CatalogError(
                "Git rejected repository ownership. Verify the checkout owner and "
                "trust before configuring Git safe.directory for this checkout."
            )
        if "not a git repository" not in probe.stderr:
            raise CatalogError("Git ownership or settings scope could not be verified.")
        target = CatalogTarget(project, project, project, "directory")
    else:
        if probe.stdout.strip() != "false":
            raise CatalogError(
                "Bare repositories do not have a supported settings scope."
            )
        top = _git(project, "rev-parse", "--show-toplevel")
        if top.returncode:
            raise CatalogError("Main checkout could not be verified.")
        main = _main_checkout(project)
        checkout = Path(top.stdout.removesuffix("\n"))
        if not checkout.is_dir():
            raise CatalogError("Main checkout is unavailable.")
        if main.is_symlink() or checkout.is_symlink():
            raise CatalogError("Symlinked checkout roots are unsupported.")
        target = CatalogTarget(
            project, checkout.resolve(), main.resolve(), "repository"
        )
    if target.root in {Path.home().resolve(), Path("/")}:
        raise CatalogError(
            "Home-root and filesystem-root settings scopes are unsupported."
        )
    if scope is not None and scope != target.scope:
        raise CatalogError(f"This project requires --scope {target.scope}.")
    for path in (target.settings, target.journal, target.lock):
        _ordinary_path(path, target.root)
    return target


def _bytes(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _object(raw: bytes | None, label: str) -> dict:
    if raw is None:
        return {}
    try:
        value = json.loads(raw)
    except (ValueError, UnicodeError):
        raise CatalogError(
            f"Invalid {label} JSON; no settings were replaced."
        ) from None
    if not isinstance(value, dict):
        raise CatalogError(f"{label} must be a JSON object.")
    return value


def _settings(raw: bytes | None) -> dict:
    value = _object(raw, "Claude settings")
    if "disableBundledSkills" in value and not isinstance(
        value["disableBundledSkills"], bool
    ):
        raise CatalogError("disableBundledSkills must be boolean.")
    overrides = value.get("skillOverrides", {})
    if not isinstance(overrides, dict) or any(
        not isinstance(v, str) for v in overrides.values()
    ):
        raise CatalogError("skillOverrides must map skill names to string values.")
    return value


def _value(settings: dict, key: str) -> dict:
    container, field = (
        (settings, "disableBundledSkills")
        if key == "bundled"
        else (settings.get("skillOverrides", {}), key[6:])
    )
    return (
        {"present": True, "value": container[field]}
        if field in container
        else dict(ABSENT)
    )


def _set_value(settings: dict, key: str, value: dict) -> None:
    if key == "bundled":
        container, field = settings, "disableBundledSkills"
    else:
        container, field = settings.setdefault("skillOverrides", {}), key[6:]
    if value["present"]:
        container[field] = value["value"]
    else:
        container.pop(field, None)
    # Keep an existing empty override object. Ownership covers keys, not the
    # container or the entire settings file.


def _valid_value(key: str, value: Any) -> bool:
    if not isinstance(value, dict) or type(value.get("present")) is not bool:
        return False
    if not value["present"]:
        return set(value) == {"present"}
    expected = bool if key == "bundled" else str
    return set(value) == {"present", "value"} and type(value["value"]) is expected


def _journal(target: CatalogTarget, *, required: bool = False) -> dict:
    raw = _bytes(target.journal)
    if raw is None:
        if required:
            raise CatalogError(
                "Restoration journal is unavailable; ownership cannot be inferred."
            )
        return {
            "schema": SCHEMA,
            "target": str(target.settings),
            "owned": {},
            "pending": {},
        }
    state = _object(raw, "Catalog journal")
    if state.get("schema") != SCHEMA:
        raise CatalogError(
            "Catalog journal has an unsupported version; automatic restoration "
            "is unavailable. Inspect the journal before recovering settings manually."
        )
    if state.get("target") != str(target.settings):
        raise CatalogError(
            "Catalog journal targets a different settings file. The repository "
            "may have moved or the journal may have been copied. Inspect "
            ".memflow/claude-catalog-state.json under the settings root and "
            "recover settings manually; automatic restoration is unavailable."
        )
    for section, fields in (
        ("owned", ("baseline", "committed")),
        ("pending", ("before", "after", "baseline")),
    ):
        entries = state.get(section)
        if not isinstance(entries, dict):
            raise CatalogError("Catalog journal is incomplete.")
        for key, entry in entries.items():
            if not (key == "bundled" or key.startswith("skill:") and len(key) > 6):
                raise CatalogError("Catalog journal contains an unsupported owned key.")
            if not isinstance(entry, dict) or any(
                not _valid_value(key, entry.get(field)) for field in fields
            ):
                raise CatalogError(
                    "Catalog journal contains invalid ownership evidence."
                )
            if section == "pending" and entry.get("operation") not in {
                "apply",
                "restore",
            }:
                raise CatalogError(
                    "Catalog journal contains an invalid pending operation."
                )
    return state


def _recover(state: dict, settings: dict) -> None:
    """Resolve each pending key without assigning ownership to unapplied intent."""
    for key, change in list(state["pending"].items()):
        current = _value(settings, key)
        if change["before"] == change["after"] or current == change["before"]:
            del state["pending"][key]
        elif current == change["after"]:
            if change["operation"] == "restore":
                state["owned"].pop(key, None)
            else:
                state["owned"][key] = {
                    "baseline": change["baseline"],
                    "committed": change["after"],
                }
            del state["pending"][key]
        # A third value belongs to another writer. Retain pending evidence and
        # prior committed ownership, but never overwrite that value.


def _write_json(path: Path, value: dict) -> None:
    fd, temporary = tempfile.mkstemp(prefix=".catalog-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _write_journal(target: CatalogTarget, state: dict) -> None:
    # Every transaction phase must recheck the path, including no-change calls.
    _ordinary_path(target.journal, target.root)
    _write_json(target.journal, state)


def _discovery(target: CatalogTarget):
    user_config = Path(
        os.environ.get("CLAUDE_CONFIG_DIR", str(Path.home() / ".claude"))
    ).expanduser()
    # Claude resolves a relative config directory from the session's start path,
    # which may be below the Git checkout used for shared settings.
    user_root = (target.project / user_config).resolve() / "skills"
    discovered = discover_claude_skills(target.checkout, user_skills_root=user_root)
    roots = {"project": str(target.checkout / ".claude/skills"), "user": str(user_root)}
    return discovered, roots


def _summary(
    target: CatalogTarget, state: dict, settings: dict, conflicts: list[str]
) -> dict:
    discovery, roots = _discovery(target)
    active = [
        key
        for key, owner in state["owned"].items()
        if _value(settings, key) == owner["committed"]
    ]
    return {
        "supported": True,
        "settings_path": str(target.settings),
        "scope": target.scope,
        "journal_path": str(target.journal),
        "discovery_roots": roots,
        "discovered_skills": sorted({skill.name for skill in discovery.skills}),
        "owned_keys": sorted(state["owned"]),
        "active_keys": sorted(active),
        "pending_keys": sorted(state["pending"]),
        "conflicts": sorted(set(conflicts)),
        "warnings": list(discovery.warnings),
        "scope_note": "Shared by the main checkout and linked worktrees; name overrides can affect corresponding skills in other worktrees."
        if target.scope == "repository"
        else "Applies to this directory's local Claude settings.",
        "limitations": [
            "Plugin skills and dynamically loaded native skills are not exhaustively covered.",
            "The advisory lock coordinates MemFlow only; byte checks cannot eliminate external check/replace races or identical-value edits.",
        ],
    }


def catalog_status(project: Path) -> dict:
    """Inspect state without creating directories, locks, journals, or settings."""
    target = None
    try:
        target = resolve_target(project)
        settings = _settings(_bytes(target.settings))
        state = _journal(target)
        _recover(state, settings)
        conflicts = [
            key
            for key, owner in state["owned"].items()
            if _value(settings, key) != owner["committed"]
        ]
        result = _summary(target, state, settings, conflicts)
        result["restoration"] = (
            "available" if target.journal.exists() else "unavailable"
        )
        return result
    except (CatalogError, OSError) as exc:
        return {
            "supported": False,
            "settings_path": str(target.settings) if target else None,
            "scope": target.scope if target else "unverified",
            "message": str(exc),
            "restoration": "unavailable",
        }


def native_catalog_mode(project: Path) -> str:
    """Restrictions exist only when current settings match retained ownership."""
    try:
        target = resolve_target(project)
        settings = _settings(_bytes(target.settings))
        state = _journal(target, required=True)
        _recover(state, settings)
        modes = [
            _value(settings, key).get("value")
            for key, owner in state["owned"].items()
            if _value(settings, key) == owner["committed"] and key.startswith("skill:")
        ]
        if "off" in modes:
            return "disabled"
        if "user-invocable-only" in modes or (
            "bundled" in state["owned"]
            and _value(settings, "bundled") == state["owned"]["bundled"]["committed"]
        ):
            return "hidden_or_minimized"
    except (CatalogError, OSError):
        pass
    return "visible"


def change_catalog(project: Path, *, mode: str, scope: str) -> dict:
    if mode not in {"minimize", "disable", "restore"}:
        raise CatalogError("Choose minimize, disable, or restore explicitly.")
    if scope not in {"repository", "directory"}:
        raise CatalogError("An explicit repository or directory scope is required.")
    target = resolve_target(project, scope)
    target.journal.parent.mkdir(exist_ok=True)
    lock_fd = os.open(target.lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(lock_fd, "a") as lock:
        deadline = time.monotonic() + 5
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise CatalogError("Catalog is busy; retry the explicit operation.")
                time.sleep(0.05)
        # Read fresh state under the canonical target's lock, shared by worktrees.
        target = resolve_target(project, scope)
        raw = _bytes(target.settings)
        settings = _settings(raw)
        state = _journal(target, required=mode == "restore")
        _recover(state, settings)
        prior = copy.deepcopy(state)
        updated = copy.deepcopy(settings)
        conflicts = list(state["pending"])
        if mode == "restore":
            desired = {key: owner["baseline"] for key, owner in state["owned"].items()}
        else:
            discovery, _ = _discovery(target)
            desired = {
                "skill:" + skill.name: {
                    "present": True,
                    "value": "off" if mode == "disable" else "user-invocable-only",
                }
                for skill in discovery.skills
            }
            # Repeated mode changes include previously owned skills that are no
            # longer discoverable from the current checkout.
            for key in state["owned"]:
                if key.startswith("skill:"):
                    desired[key] = {
                        "present": True,
                        "value": "off" if mode == "disable" else "user-invocable-only",
                    }
            desired["bundled"] = {"present": True, "value": True}
        changes = {}
        for key, after in desired.items():
            before = _value(settings, key)
            owner = state["owned"].get(key)
            if key in state["pending"]:
                conflicts.append(key)
                continue
            if mode == "restore" and owner and before == owner["baseline"]:
                # Manual restoration already reached the original presence/value.
                # Release ownership without rewriting that setting.
                del state["owned"][key]
                continue
            if owner and before != owner["committed"]:
                conflicts.append(key)
                continue
            if not owner and key.startswith("skill:") and before["present"]:
                conflicts.append(key)
                continue
            if before == after:
                continue
            changes[key] = {
                "before": before,
                "after": after,
                "baseline": owner["baseline"] if owner else before,
                "operation": "restore" if mode == "restore" else "apply",
            }
            _set_value(updated, key, after)
        state["pending"].update(changes)
        if changes:
            # Pending intent never overwrites committed ownership.
            _write_journal(target, state)
            target.settings.parent.mkdir(exist_ok=True)
            for path in (target.settings, target.journal):
                _ordinary_path(path, target.root)
            if _bytes(target.settings) != raw:
                # These intents were never applied. Do not let recovery claim an
                # external value matching our abandoned proposal as ownership.
                _write_journal(target, prior)
                raise CatalogError(
                    "Claude settings changed externally; no settings were replaced."
                )
            _write_json(target.settings, updated)
            _recover(state, updated)
        _write_journal(target, state)
        result = _summary(target, state, updated, conflicts)
        result["changed"] = bool(changes)
        result["restoration"] = (
            "incomplete"
            if mode == "restore" and (state["owned"] or state["pending"])
            else "available"
        )
        return result
