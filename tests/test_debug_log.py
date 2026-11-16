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
