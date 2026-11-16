# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

import fcntl
import json
import multiprocessing
import os
import time
from pathlib import Path

import pytest

from memflow import debug_log as debug


@pytest.fixture
def logs(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_DEBUG", "true")
    return tmp_path / "memflow/debug"


def observer():
    return debug.Observer(
        {"session_id": "../../session", "prompt_id": "p", "prompt": "한글\nfull\ttext"},
        "memflow",
    )


def read(logs):
    return [
        json.loads(line)
        for path in logs.glob("*.jsonl")
        for line in path.read_text().splitlines()
    ]


@pytest.mark.parametrize("option", [None, "false", "TRUE", "1", "yes", ""])
def test_only_explicit_true_enables(logs, monkeypatch, option):
    if option is None:
        monkeypatch.delenv("CLAUDE_PLUGIN_OPTION_DEBUG")
    else:
        monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_DEBUG", option)
    observer().prompt()
    assert not logs.exists()


def test_exact_private_records(logs):
    obs = observer()
    obs.prompt()
    obs.catalog("<retrieved_skills>\nraw\n</retrieved_skills>\n", [])
    records = read(logs)
    assert records[0]["prompt"] == "한글\nfull\ttext"
    assert records[1]["text"] == "<retrieved_skills>\nraw\n</retrieved_skills>\n"
    assert logs.stat().st_mode & 0o777 == 0o700
    assert next(logs.iterdir()).stat().st_mode & 0o777 == 0o600
    assert len({r["event_id"] for r in records}) == 2


def test_source_is_normalized_and_credential_free(monkeypatch):
    monkeypatch.setenv(
        "CLAUDE_PLUGIN_OPTION_SERVICE_URL",
        "https://user:secret@EXAMPLE.com:443/base/?token=secret#secret",
    )
    one = debug.source_identity("memflow")
    monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_SERVICE_URL", "https://example.com/base")
    assert one == debug.source_identity("memflow")
    monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_QDRANT_URL", "http://qdrant:6333")
    first = debug.source_identity("memflow-local")
    monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_QDRANT_COLLECTION", "other")
    assert first != debug.source_identity("memflow-local")
    monkeypatch.delenv("CLAUDE_PLUGIN_OPTION_SERVICE_URL")
    assert debug.source_identity("memflow") is None


def test_partial_tail_and_concurrent_appends(logs):
    observer().prompt()
    path = next(logs.iterdir())
    with path.open("ab") as stream:
        stream.write(b'{"partial":')
    ctx = multiprocessing.get_context("fork")
    processes = [
        ctx.Process(target=lambda: [observer().prompt() for _ in range(10)])
        for _ in range(4)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(5)
        assert process.exitcode == 0
    lines = path.read_text().splitlines()
    assert lines[1] == '{"partial":'
    assert len([json.loads(line) for i, line in enumerate(lines) if i != 1]) == 41


def test_contention_is_bounded(logs, capsys):
    observer().prompt()
    with next(logs.iterdir()).open() as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        start = time.monotonic()
        observer().prompt()
        assert time.monotonic() - start < 1
    assert len(read(logs)) == 1
    assert "could not be saved" in capsys.readouterr().err


@pytest.mark.parametrize("target", ["directory", "file", "fifo", "hardlink"])
def test_unsafe_targets_are_rejected(logs, tmp_path, target):
    other = tmp_path / "other"
    other.mkdir()
    secret = other / "secret"
    secret.write_text("preserve")
    if target == "directory":
        logs.parent.mkdir()
        logs.symlink_to(other, target_is_directory=True)
    else:
        observer().prompt()
        path = next(logs.iterdir())
        path.unlink()
        if target == "file":
            path.symlink_to(secret)
        elif target == "hardlink":
            os.link(secret, path)
        else:
            os.mkfifo(path)
    observer().prompt()
    assert secret.read_text() == "preserve"
    assert sorted(p.name for p in other.iterdir()) == ["secret"]


def test_write_error_and_missing_session_are_safe(logs, monkeypatch, capsys):
    debug.Observer({"prompt": "private"}, "memflow").prompt()
    assert not logs.exists()
    monkeypatch.setattr(
        os, "write", lambda *args: (_ for _ in ()).throw(OSError("private error"))
    )
    observer().prompt()
    err = capsys.readouterr().err
    assert "private" not in err
    assert "could not be saved" in err


def test_relative_xdg_falls_back(monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", "relative")
    assert debug.log_root() == Path.home() / ".local/state/memflow/debug"


def test_local_observes_post_dedupe_output_and_preserves_prompt_ids(logs, tmp_path):
    from memflow.claude_hook import run_hook
    from tests.test_claude_hook import (
        _catalog_config_path,
        _hook_input,
        _manager_with_skill,
    )

    manager = _manager_with_skill(tmp_path)
    config = _catalog_config_path(
        tmp_path,
        claude={
            "session_dedupe": {
                "rollout": "enforce",
                "state_dir": str(tmp_path / "sessions"),
            }
        },
    )
    for prompt_id in ("first", "second"):
        output = run_hook(
            _hook_input("same\ntext", prompt_id=prompt_id),
            config_path=config,
            manager_factory=lambda _: manager,
        )
        if prompt_id == "first":
            assert (
                read(logs)[-1]["text"]
                == json.loads(output)["hookSpecificOutput"]["additionalContext"]
            )
            assert read(logs)[-1]["skills"][0]["score"] == 0.8
        else:
            assert output == ""
            assert read(logs)[-1]["text"] == ""
            assert read(logs)[-1]["skills"] == []
    assert [r["prompt_id"] for r in read(logs) if r["event"] == "prompt"] == [
        "first",
        "second",
    ]


def test_body_rendering_never_logs_body(logs, tmp_path):
    from memflow.claude_hook import run_hook
    from tests.test_claude_hook import _config_path, _hook_input, _manager_with_skill

    manager = _manager_with_skill(tmp_path, body="# PRIVATE_BODY")
    output = run_hook(
        _hook_input("task"),
        config_path=_config_path(tmp_path),
        manager_factory=lambda _: manager,
    )
    assert "PRIVATE_BODY" in output
    rows = read(logs)
    assert rows[-1]["event"] == "catalog_unavailable"
    assert rows[-1]["reason"] == "non_catalog_rendering"
    assert "PRIVATE_BODY" not in json.dumps(rows)
    assert "skills" not in rows[-1] and "text" not in rows[-1]


@pytest.mark.parametrize("plugin", ["memflow", "memflow-local"])
def test_read_observer_precedes_backend_and_lifecycle(
    logs, tmp_path, plugin, monkeypatch
):
    from memflow import claude_hook, remote_client

    payload = {
        "session_id": "s",
        "prompt_id": "p",
        "agent_id": "agent",
        "hook_event_name": "PreToolUse",
        "tool_name": f"mcp__plugin_{plugin}_memflow__read_skill",
        "tool_input": {"skill_id": "a"},
        "tool_use_id": "call",
        "tool_response": "PRIVATE_RESPONSE",
    }

    def forbidden(*args, **kwargs):
        raise AssertionError("ordinary hook dispatch")

    monkeypatch.setattr(claude_hook, "load_hook_config", forbidden)
    monkeypatch.setattr(remote_client, "ClaudeSessionStateStore", forbidden)
    if plugin == "memflow":
        assert remote_client.run_hook(payload, tmp_path) == {}
    else:
        assert claude_hook.run_hook(json.dumps(payload)) == ""
    row = read(logs)[0]
    assert row["event"] == "read_skill_called"
    assert row["agent_id"] == "agent" and row["tool_use_id"] == "call"
    assert "PRIVATE_RESPONSE" not in json.dumps(row)


def test_log_failure_does_not_hide_local_catalog(logs, tmp_path, monkeypatch):
    from memflow.claude_hook import run_hook
    from tests.test_claude_hook import (
        _catalog_config_path,
        _hook_input,
        _manager_with_skill,
    )

    manager = _manager_with_skill(tmp_path)
    monkeypatch.setattr(debug, "append", lambda _: (_ for _ in ()).throw(OSError()))
    assert "retrieved_skills" in run_hook(
        _hook_input("task"),
        config_path=_catalog_config_path(tmp_path),
        manager_factory=lambda _: manager,
    )


@pytest.mark.parametrize("failure", ["factory", "search", "timeout", "config", "empty"])
def test_local_failures_are_distinct_from_empty_output(
    logs, tmp_path, monkeypatch, failure
):
    from memflow import claude_hook
    from tests.test_claude_hook import (
        _catalog_config_path,
        _hook_input,
        _manager_with_skill,
    )

    manager = _manager_with_skill(tmp_path)
    config = _catalog_config_path(tmp_path)

    def fail(*args, **kwargs):
        raise RuntimeError("PRIVATE_BACKEND_DETAILS")

    def factory(_):
        return manager

    if failure == "factory":
        factory = fail
    elif failure == "search":
        monkeypatch.setattr(manager, "search_skills", fail)
    elif failure == "timeout":

        def timeout(*args, **kwargs):
            raise claude_hook.RetrievalTimeoutError("PRIVATE_BACKEND_DETAILS")

        monkeypatch.setattr(manager, "search_skills", timeout)
    elif failure == "config":
        monkeypatch.setattr(claude_hook, "load_hook_config", fail)
    else:
        manager.store.search_results = []
    assert (
        claude_hook.run_hook(
            _hook_input("task"), config_path=config, manager_factory=factory
        )
        == ""
    )
    rows = read(logs)
    assert rows[0]["event"] == "prompt"
    if failure == "empty":
        assert rows[-1]["event"] == "catalog" and rows[-1]["text"] == ""
    else:
        assert rows[-1]["event"] == "catalog_unavailable"
        assert rows[-1]["reason"] == "retrieval_failed"
        assert "text" not in rows[-1] and "skills" not in rows[-1]
    assert "PRIVATE_BACKEND_DETAILS" not in json.dumps(rows)


@pytest.mark.parametrize("prompt", ["task", ""])
@pytest.mark.parametrize("enabled", [True, False])
def test_local_audit_write_failure_is_distinct_from_retrieval(
    logs, tmp_path, monkeypatch, prompt, enabled
):
    from memflow.claude_hook import run_hook
    from tests.test_claude_hook import (
        _catalog_config_path,
        _hook_input,
        _manager_with_skill,
    )

    monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_DEBUG", str(enabled).lower())
    manager = _manager_with_skill(tmp_path)
    audit_path = tmp_path / "private-audit.jsonl"
    audit_path.mkdir()
    config = _catalog_config_path(
        tmp_path,
        retrieval={"include_cwd_in_query": False},
        logging={"path": str(audit_path)},
    )
    assert (
        run_hook(
            _hook_input(prompt), config_path=config, manager_factory=lambda _: manager
        )
        == ""
    )
    assert len(manager.store.search_calls) == int(bool(prompt))
    rows = read(logs)
    if not enabled:
        assert not rows and not logs.exists()
        return
    assert [row["event"] for row in rows] == ["prompt", "catalog_unavailable"]
    assert rows[-1]["reason"] == "audit_write_failed"
    assert "text" not in rows[-1] and "skills" not in rows[-1]
    assert str(audit_path) not in json.dumps(rows)


@pytest.mark.parametrize("profile", ["local", "remote"])
def test_disabled_launcher_never_checks_runtime(tmp_path, profile):
    import subprocess

    script = Path(__file__).resolve().parents[1] / "scripts/plugin-runtime.sh"
    for value in ("false", "", "invalid"):
        result = subprocess.run(
            [
                "/bin/sh",
                str(script),
                "hook",
                "--profile",
                profile,
                "--event",
                "debug-read",
            ],
            input="{}",
            text=True,
            capture_output=True,
            env={"PATH": "/missing", "CLAUDE_PLUGIN_OPTION_DEBUG": value},
            timeout=1,
        )
        assert result.returncode == 0
        assert not result.stdout and not result.stderr
