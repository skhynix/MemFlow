# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Remote restoration success, failure and execution-owned file lifetime."""

import json
import multiprocessing
import os
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode

import httpx
import pytest

import memflow.remote_client as client
from memflow.claude_session_state import ClaudeSessionStateStore
from memflow.skill_read import skill_read_metadata
from tests.test_mcp_server import _skill_record

OWNER = "a" * 64
OTHER_OWNER = "b" * 64


@pytest.fixture
def remote(monkeypatch):
    record = _skill_record()
    pending = {
        "status": "requires_local_restore",
        "id": record.id,
        "download_path": "bundles?" + urlencode({"skill_id": record.id}),
        "bundle_digest": record.bundle["digest"],
    }
    payload = {
        "hook_event_name": "PostToolUse",
        "session_id": "conversation-one",
        "tool_name": client.READ_SKILL_TOOL,
        "tool_input": {"skill_id": record.id},
        "tool_response": [{"type": "text", "text": json.dumps(pending)}],
    }
    downloaded = {**skill_read_metadata(record), "bundle": record.bundle}
    monkeypatch.setenv(
        "CLAUDE_PLUGIN_OPTION_SERVICE_URL", "https://service.test/prefix/"
    )
    monkeypatch.setattr(client, "download_bundle", lambda base, id: downloaded)
    return payload, downloaded, pending


def result(output):
    value = output["hookSpecificOutput"]
    assert value["hookEventName"] == "PostToolUse"
    assert isinstance(value["updatedMCPToolOutput"], list)
    return json.loads(value["updatedMCPToolOutput"][0]["text"])


def event(name, session="conversation-one", **extra):
    return {"hook_event_name": name, "session_id": session, **extra}


def test_success_restores_fresh_complete_files_and_records_metadata(tmp_path, remote):
    payload, downloaded, _ = remote
    one = result(client.run_hook(payload, tmp_path, OWNER))
    two = result(client.run_hook(payload, tmp_path, OWNER))
    assert set(one) == {
        "id",
        "name",
        "content",
        "trust_mode",
        "skill_root",
        "bundle_digest",
    }
    assert one["skill_root"] != two["skill_root"]
    assert Path(one["skill_root"]).is_absolute()
    assert (Path(one["skill_root"]) / "SKILL.md").read_text() == downloaded["content"]
    state = ClaudeSessionStateStore(tmp_path / "remote-sessions").load(
        payload["session_id"]
    )
    assert list(state.state.skill_reads) == [one["id"]]
    persisted = next((tmp_path / "remote-sessions").glob("*.json")).read_text()
    assert downloaded["content"] not in persisted
    assert "skill_root" not in persisted


def _restore_process(payload, downloaded, data, entered, release, outputs):
    os.environ["CLAUDE_PLUGIN_OPTION_SERVICE_URL"] = "https://service.test"

    def download(*args):
        if release is None:
            entered.set()
        return downloaded

    client.download_bundle = download
    if release is not None:
        restore = client.restore_bundle

        def slow_restore(*args):
            entered.set()
            assert release.wait(10)
            return restore(*args)

        client.restore_bundle = slow_restore
    outputs.put(result(client.run_hook(payload, data, OWNER)))


def test_parallel_process_reads_wait_and_restore_distinct_roots(tmp_path, remote):
    payload, downloaded, _ = remote
    second_id = "skill:second"
    second_payload = {
        **payload,
        "tool_input": {"skill_id": second_id},
        "tool_response": {
            **client._pending_result(payload["tool_response"]),
            "id": second_id,
            "download_path": "bundles?" + urlencode({"skill_id": second_id}),
        },
    }
    context = multiprocessing.get_context("spawn")
    first_entered, second_downloaded, release = (
        context.Event(),
        context.Event(),
        context.Event(),
    )
    outputs = context.Queue()
    first = context.Process(
        target=_restore_process,
        args=(payload, downloaded, tmp_path, first_entered, release, outputs),
    )
    second = context.Process(
        target=_restore_process,
        args=(
            second_payload,
            {**downloaded, "id": second_id},
            tmp_path,
            second_downloaded,
            None,
            outputs,
        ),
    )
    try:
        first.start()
        assert first_entered.wait(10)
        second.start()
        assert second_downloaded.wait(10)
        second.join(timeout=1.2)
        assert second.is_alive()
        release.set()
        first.join(timeout=10)
        second.join(timeout=10)
        assert first.exitcode == second.exitcode == 0
        restored = [outputs.get(timeout=1), outputs.get(timeout=1)]
    finally:
        release.set()
        for process in (first, second):
            if process.pid is not None:
                process.join(timeout=2)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=2)
        outputs.close()
        outputs.join_thread()
    assert {entry["id"] for entry in restored} == {downloaded["id"], second_id}
    roots = {entry["skill_root"] for entry in restored}
    assert len(roots) == 2
    for root in roots:
        assert (Path(root) / "SKILL.md").read_text() == downloaded["content"]
    state = ClaudeSessionStateStore(tmp_path / "remote-sessions").load(
        payload["session_id"]
    )
    assert set(state.state.skill_reads) == {downloaded["id"], second_id}
    client.ExecutionFiles(tmp_path, OWNER).cleanup()
    assert all(not Path(root).exists() for root in roots)


@pytest.mark.parametrize("with_alarm", [False, True])
def test_busy_restore_uses_total_budget_and_preserves_prior_files(
    tmp_path, remote, monkeypatch, with_alarm
):
    payload, downloaded, _ = remote
    previous = result(client.run_hook(payload, tmp_path, OWNER))
    monkeypatch.setattr(client, "RESTORE_SECONDS", 1)

    def slow_download(*args):
        time.sleep(0.7)
        return downloaded

    monkeypatch.setattr(client, "download_bundle", slow_download)
    files = client.ExecutionFiles(tmp_path, OWNER)
    with files.locked(deadline=time.monotonic() + 5):
        started = time.monotonic()
        if with_alarm:
            output = client.run_hook(payload, tmp_path, OWNER)
        else:
            # Worker threads use the explicit deadline without a SIGALRM timer.
            with ThreadPoolExecutor(max_workers=1) as pool:
                output = pool.submit(client.run_hook, payload, tmp_path, OWNER).result(
                    timeout=3
                )
        elapsed = time.monotonic() - started
    failure = result(output)
    assert failure["status"] == "local_restore_failed"
    assert failure["failure_reason"] == "lock_timeout"
    assert "Retry read_skill" in failure["message"]
    assert "skill_root" not in failure
    assert 0.9 <= elapsed < 1.5
    assert list(files.root.glob("*/SKILL.md")) == [
        Path(previous["skill_root"]) / "SKILL.md"
    ]
    state = ClaudeSessionStateStore(tmp_path / "remote-sessions").load(
        payload["session_id"]
    )
    assert list(state.state.skill_reads) == [previous["id"]]


def test_overall_timer_during_lock_wait_reports_busy(tmp_path):
    files = client.ExecutionFiles(tmp_path, OWNER)
    with files.locked(deadline=time.monotonic() + 5):
        with pytest.raises(client._ExecutionBusy):
            with client.retrieval_timeout(50):
                with files.locked(deadline=time.monotonic() + 5):
                    pytest.fail("The occupied execution lock cannot be acquired")


def test_cleanup_has_an_independent_short_lock_budget(tmp_path, remote, monkeypatch):
    payload, _, _ = remote
    restored = result(client.run_hook(payload, tmp_path, OWNER))
    files = client.ExecutionFiles(tmp_path, OWNER)
    monkeypatch.setattr(client, "CLEANUP_LOCK_SECONDS", 0.1)
    with files.locked(deadline=time.monotonic() + 5):
        started = time.monotonic()
        with pytest.raises(client._ExecutionBusy):
            files.cleanup()
        assert time.monotonic() - started < 0.8
        assert Path(restored["skill_root"]).exists()
    files.cleanup()
    assert not Path(restored["skill_root"]).exists()


@pytest.mark.parametrize("shape", ["structured", "content", "direct", "text"])
def test_known_mcp_envelopes(tmp_path, remote, shape):
    payload, _, pending = remote
    payload["tool_response"] = {
        "structured": {"structuredContent": pending},
        "content": {"content": payload["tool_response"]},
        "direct": pending,
        "text": json.dumps(pending),
    }[shape]
    assert "skill_root" in result(client.run_hook(payload, tmp_path, OWNER))


@pytest.mark.parametrize(
    "failure",
    [
        "pending_id",
        "download_url",
        "download_id",
        "trust",
        "digest",
        "corrupt",
        "no_bundle",
        "missing_session",
        "remote_error",
    ],
)
def test_failures_have_no_usable_root_or_new_history(tmp_path, remote, failure):
    payload, downloaded, pending = remote
    if failure == "pending_id":
        pending["id"] = "different"
    elif failure == "download_url":
        pending["download_path"] = "https://unrelated.test/bundles"
    elif failure == "download_id":
        downloaded["id"] = "different"
    elif failure == "trust":
        downloaded["trust_mode"] = "blocked"
    elif failure == "digest":
        downloaded["bundle"]["digest"] = "0" * 64
    elif failure == "corrupt":
        downloaded["bundle"]["files"][0]["data"] = "AAAA"
    elif failure == "no_bundle":
        downloaded["bundle"] = None
    elif failure == "missing_session":
        payload.pop("session_id")
    payload["tool_response"] = (
        pending
        if failure != "remote_error"
        else {"isError": True, "structuredContent": pending}
    )
    output = result(client.run_hook(payload, tmp_path, OWNER))
    assert output["status"] == "local_restore_failed"
    assert "skill_root" not in output
    assert not list(tmp_path.rglob("SKILL.md"))
    assert not list((tmp_path / "remote-sessions").glob("*.json"))


def test_download_failure_preserves_prior_success(tmp_path, remote, monkeypatch):
    payload, _, _ = remote
    first = result(client.run_hook(payload, tmp_path, OWNER))

    def fail(*args):
        raise TimeoutError("download timed out")

    monkeypatch.setattr(client, "download_bundle", fail)
    assert (
        result(client.run_hook(payload, tmp_path, OWNER))["status"]
        == "local_restore_failed"
    )
    assert Path(first["skill_root"]).exists()
    state = ClaudeSessionStateStore(tmp_path / "remote-sessions").load(
        payload["session_id"]
    )
    assert list(state.state.skill_reads) == [first["id"]]


def test_failed_history_write_removes_restoration(tmp_path, remote, monkeypatch):
    payload, _, _ = remote
    from memflow.claude_session_state import StateOperationResult

    monkeypatch.setattr(
        ClaudeSessionStateStore,
        "record_skill_read",
        lambda *a: StateOperationResult("write_failed"),
    )
    assert (
        result(client.run_hook(payload, tmp_path, OWNER))["status"]
        == "local_restore_failed"
    )
    assert not list(tmp_path.rglob("SKILL.md"))


def test_lifetime_clear_compact_exit_and_independent_execution(tmp_path, remote):
    payload, _, _ = remote
    first = result(client.run_hook(payload, tmp_path, OWNER))
    foreign = result(
        client.run_hook({**payload, "session_id": "foreign"}, tmp_path, OTHER_OWNER)
    )
    guidance = client.run_hook(event("SessionStart", source="compact"), tmp_path, OWNER)
    assert first["id"] in json.dumps(guidance)
    assert Path(first["skill_root"]).exists()
    client.run_hook(event("SessionEnd", reason="clear"), tmp_path, OWNER)
    client.run_hook(
        event("SessionStart", "conversation-two", source="clear"), tmp_path, OWNER
    )
    assert Path(first["skill_root"]).exists()
    assert (
        not ClaudeSessionStateStore(tmp_path / "remote-sessions")
        .load("conversation-one")
        .state.skill_reads
    )
    second = result(
        client.run_hook({**payload, "session_id": "conversation-two"}, tmp_path, OWNER)
    )
    client.run_hook(
        event("SessionEnd", "conversation-two", reason="prompt_input_exit"),
        tmp_path,
        OWNER,
    )
    assert not Path(first["skill_root"]).exists()
    assert not Path(second["skill_root"]).exists()
    assert Path(foreign["skill_root"]).exists()
    history = ClaudeSessionStateStore(tmp_path / "remote-sessions").load(
        "conversation-two"
    )
    assert second["id"] in history.state.skill_reads


def test_resume_guidance_does_not_restore_or_record_a_read(
    tmp_path, remote, monkeypatch
):
    payload, _, _ = remote
    first = result(client.run_hook(payload, tmp_path, OWNER))
    client.run_hook(event("SessionEnd", reason="other"), tmp_path, OWNER)
    before = (
        ClaudeSessionStateStore(tmp_path / "remote-sessions")
        .load("conversation-one")
        .state.skill_reads
    )

    def unexpected(*args):
        raise AssertionError("resume must not download")

    monkeypatch.setattr(client, "download_bundle", unexpected)
    guidance = client.run_hook(
        event("SessionStart", source="resume"), tmp_path, OTHER_OWNER
    )
    text = guidance["hookSpecificOutput"]["additionalContext"]
    assert "expired" in text and first["id"] in text
    assert "relevant" in text and "automatically" in text
    after = (
        ClaudeSessionStateStore(tmp_path / "remote-sessions")
        .load("conversation-one")
        .state.skill_reads
    )
    assert before == after
    assert not list(tmp_path.rglob("SKILL.md"))


def test_other_tool_does_not_trigger_download(tmp_path, remote, monkeypatch):
    payload, _, _ = remote
    monkeypatch.setattr(
        client, "execution_id", lambda: pytest.fail("must not inspect ownership")
    )
    assert (
        client.run_hook({**payload, "tool_name": "mcp__other__read_skill"}, tmp_path)
        == {}
    )


def test_download_uses_configured_origin_and_rejects_redirects(monkeypatch):
    real_client = httpx.Client
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(302, headers={"location": "https://elsewhere.test"})

    monkeypatch.setattr(
        client.httpx,
        "Client",
        lambda **kw: real_client(transport=httpx.MockTransport(respond), **kw),
    )
    with pytest.raises(httpx.HTTPStatusError):
        client.download_bundle("https://service.test/prefix", "skill:/a?b")
    assert len(requests) == 1
    assert requests[0].url.path == "/prefix/bundles"
    assert requests[0].url.params["skill_id"] == "skill:/a?b"


@pytest.mark.parametrize("phase", ["headers", "body", "trailers"])
def test_download_deadline_covers_entire_http_transfer(monkeypatch, phase):
    monkeypatch.setattr(client, "DOWNLOAD_SECONDS", 0.2)
    stopped = threading.Event()
    connected = threading.Event()
    headers = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n"
    prefix, drip, suffix = {
        "headers": (headers + b"X-Slow: ", b"a", b"\r\n\r\n2\r\n{}\r\n0\r\n\r\n"),
        "body": (headers + b"\r\n2\r\n{}\r\n", b"1\r\n \r\n", b"0\r\n\r\n"),
        "trailers": (headers + b"\r\n2\r\n{}\r\n0\r\nX-Slow: ", b"a", b"\r\n\r\n"),
    }[phase]

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(2)

        def serve():
            try:
                connection, _ = listener.accept()
                with connection:
                    connection.settimeout(2)
                    connection.recv(8192)
                    connected.set()
                    connection.sendall(prefix)
                    for _ in range(40):
                        if stopped.wait(0.03):
                            return
                        connection.sendall(drip)
                    connection.sendall(suffix)
            except OSError:
                # The peer may close while the server sends the response.
                pass

        worker = threading.Thread(target=serve)
        worker.start()
        started = time.monotonic()
        try:
            with pytest.raises(TimeoutError):
                client.download_bundle(
                    f"http://127.0.0.1:{listener.getsockname()[1]}", "skill"
                )
            assert time.monotonic() - started < 0.9
            assert connected.is_set()
        finally:
            stopped.set()
            worker.join(timeout=3)
            assert not worker.is_alive()


def test_download_timeout_does_not_wait_for_dns_at_process_exit():
    probe = """
import json, socket, time
import memflow.remote_client as client

def resolve(*args, **kwargs):
    print("resolving", flush=True)
    time.sleep(5)
    raise socket.gaierror("unavailable")

socket.getaddrinfo = resolve
client.DOWNLOAD_SECONDS = 0.2
started = time.monotonic()
try:
    client.download_bundle("http://service.test", "skill")
except TimeoutError:
    print(json.dumps({"elapsed": time.monotonic() - started}), flush=True)
else:
    raise AssertionError("Expected a download timeout")
"""
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=3,
        check=True,
    )
    lines = completed.stdout.splitlines()
    assert lines[0] == "resolving"
    assert json.loads(lines[1])["elapsed"] < 0.9


def test_download_can_run_inside_an_async_caller(monkeypatch):
    import asyncio

    real_client = httpx.Client
    monkeypatch.setattr(
        client.httpx,
        "Client",
        lambda **kw: real_client(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json={})),
            **kw,
        ),
    )

    async def call():
        return client.download_bundle("https://service.test", "skill")

    assert asyncio.run(call()) == {}


def test_execution_id_is_stable_and_not_conversation_key(monkeypatch):
    monkeypatch.setenv("CLAUDE_PID", str(os.getpid()))
    first = client.execution_id()
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "after-clear")
    assert client.execution_id() == first
    monkeypatch.delenv("CLAUDE_PID")
    with pytest.raises(RuntimeError, match="restart"):
        client.execution_id()
