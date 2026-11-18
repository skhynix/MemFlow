# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

import json
import time

import pytest
from mcp.types import CallToolResult, TextContent

from memflow import remote_client as remote

CATALOG = "<retrieved_skills><skill><id>a</id><name>A</name></skill></retrieved_skills>"
OUTPUT = {
    "hookSpecificOutput": {
        "hookEventName": "UserPromptSubmit",
        "additionalContext": CATALOG,
    }
}
SKILLS = [{"id": "a", "name": "A", "rank": 1, "score": 0.8}]


def response(envelope):
    return CallToolResult(content=[TextContent(type="text", text=json.dumps(envelope))])


@pytest.mark.parametrize(
    "skills",
    [
        [{"id": "a", "name": "A", "rank": 1, "score": 10**400}],
        None,
        {},
        [{"id": "wrong", "name": "A", "rank": 1, "score": 0.8}],
        [{"id": "a", "name": "A", "rank": 1, "score": float("nan")}],
        [{"id": "a", "name": "A", "rank": 1, "score": True}],
        [{**SKILLS[0], "score_kind": ["bad"]}],
        [],
    ],
)
def test_invalid_optional_metadata_preserves_catalog(skills):
    output, rows, _ = remote.validate_catalog_response(
        response({"hook_output": OUTPUT, "skills": skills}), True
    )
    assert output == OUTPUT and rows is None


@pytest.mark.parametrize(
    "output",
    [
        None,
        [],
        {"decision": "block"},
        {
            "hookSpecificOutput": {
                "hookEventName": "PostToolUse",
                "additionalContext": "x",
            }
        },
        {
            "hookSpecificOutput": {
                "hookEventName": "UserPromptSubmit",
                "additionalContext": 1,
            }
        },
    ],
)
def test_invalid_hook_output_is_never_forwarded(output):
    with pytest.raises(ValueError):
        remote.validate_catalog_response(response({"hook_output": output}), False)


def test_mcp_error_and_old_envelope_are_rejected():
    result = response({"hook_output": OUTPUT})
    result.isError = True
    with pytest.raises(ValueError):
        remote.validate_catalog_response(result, False)
    with pytest.raises(ValueError):
        remote.validate_catalog_response(response(OUTPUT), False)


@pytest.mark.parametrize("enabled", [False, True])
def test_one_call_and_identical_context_in_both_modes(tmp_path, monkeypatch, enabled):
    monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_DEBUG", str(enabled).lower())
    monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_SERVICE_URL", "http://localhost")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    calls = []

    def retrieve(*args):
        calls.append(args)
        return response(
            {"hook_output": OUTPUT, **({"skills": SKILLS} if enabled else {})}
        )

    monkeypatch.setattr(remote, "retrieve_response", retrieve)
    output = remote.run_hook(
        {
            "hook_event_name": "UserPromptSubmit",
            "prompt": "raw\nprompt",
            "session_id": "s",
            "prompt_id": "p",
        },
        tmp_path,
    )
    assert output == OUTPUT
    assert calls == [("http://localhost", "raw\nprompt", "", enabled)]
    paths = list(tmp_path.rglob("*.jsonl"))
    if enabled:
        rows = [json.loads(line) for line in paths[0].read_text().splitlines()]
        assert rows[-1]["text"] == CATALOG and rows[-1]["skills"] == SKILLS
    else:
        assert not paths


@pytest.mark.parametrize(
    "failure", ["timeout", "transport", "config", "server", "empty"]
)
@pytest.mark.parametrize("enabled", [False, True])
def test_failed_retrieval_is_distinct_from_empty_output(
    tmp_path, monkeypatch, failure, enabled
):
    monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_DEBUG", str(enabled).lower())
    monkeypatch.setenv(
        "CLAUDE_PLUGIN_OPTION_SERVICE_URL",
        "invalid" if failure == "config" else "http://localhost",
    )
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))

    def retrieve(*args):
        if failure == "timeout":
            raise TimeoutError("PRIVATE_DETAILS")
        if failure == "transport":
            raise OSError("PRIVATE_DETAILS")
        result = response({"hook_output": {}, "skills": []})
        result.isError = failure == "server"
        return result

    monkeypatch.setattr(remote, "retrieve_response", retrieve)
    assert (
        remote.retrieve_prompt({"prompt": "task", "session_id": "s", "prompt_id": "p"})
        == {}
    )
    paths = list(tmp_path.rglob("*.jsonl"))
    if not enabled:
        assert not paths
        return
    rows = [json.loads(line) for line in paths[0].read_text().splitlines()]
    if failure == "empty":
        assert rows[-1]["event"] == "catalog" and rows[-1]["text"] == ""
    else:
        assert rows[-1]["event"] == "catalog_unavailable"
        assert rows[-1]["reason"] == "retrieval_failed"
        assert "text" not in rows[-1] and "skills" not in rows[-1]
    assert "PRIVATE_DETAILS" not in json.dumps(rows)


@pytest.mark.parametrize(
    "phase", ["connection", "initialization", "retrieval", "shutdown", "dns"]
)
def test_deadline_kills_worker_in_every_phase(tmp_path, monkeypatch, phase):
    import subprocess
    import sys

    marker = tmp_path / "entered"
    code = r"""
import asyncio, socket, sys, time
from contextlib import asynccontextmanager
from pathlib import Path
import mcp, mcp.client.streamable_http
from mcp.types import CallToolResult, TextContent
from memflow import remote_client as remote
phase, marker = sys.argv[1:]
def stall(at):
    if phase == at:
        Path(marker).write_text(at)
        time.sleep(10)
@asynccontextmanager
async def transport(*args, **kwargs):
    stall("connection")
    try:
        yield None, None, None
    finally:
        stall("shutdown")
class Session:
    def __init__(self, *args): pass
    async def __aenter__(self): return self
    async def __aexit__(self, *args): pass
    async def initialize(self): stall("initialization")
    async def send_request(self, *args):
        stall("retrieval")
        return CallToolResult(content=[TextContent(type="text", text='{"hook_output":{},"skills":[]}')])
if phase == "dns":
    def resolver(*args, **kwargs):
        stall("dns")
        raise socket.gaierror("fixture")
    socket.getaddrinfo = resolver
else:
    mcp.ClientSession = Session
    mcp.client.streamable_http.streamable_http_client = transport
sys.argv = [sys.argv[0], "_retrieve"]
remote.main()
"""
    real_run = subprocess.run
    workers = []

    def launch(command, **kwargs):
        assert command[-1] == "_retrieve"
        # Use the real worker entrypoint with only the transport dependency stalled.
        try:
            return real_run([sys.executable, "-c", code, phase, str(marker)], **kwargs)
        except subprocess.TimeoutExpired as exc:
            workers.append(exc)
            raise

    monkeypatch.setattr(remote.subprocess, "run", launch)
    monkeypatch.setattr(remote, "RETRIEVAL_SECONDS", 1.5)
    monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_DEBUG", "true")
    monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_SERVICE_URL", "http://fixture.invalid")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    start = time.monotonic()
    assert (
        remote.run_hook(
            {
                "hook_event_name": "UserPromptSubmit",
                "session_id": "s",
                "prompt_id": "p",
                "prompt": "task",
            },
            tmp_path,
        )
        == {}
    )
    assert time.monotonic() - start < 2.5
    assert marker.read_text() == phase  # Did not just time out during imports.
    assert len(workers) == 1
    path = next(tmp_path.rglob("*.jsonl"))
    before = path.read_bytes()
    time.sleep(0.1)
    assert path.read_bytes() == before
    assert CATALOG.encode() not in before
