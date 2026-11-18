#!/usr/bin/env python3
# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Exercise product plugins in real Claude Code with a deterministic model fixture.

No authenticated model or live backend is used here. Model requests, hook events,
and a machine-readable verification report stay in an isolated temporary folder.
Run: uv run python scripts/check-remote-host.py
"""

import argparse
import asyncio
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
ROOT = Path(os.environ.get("MEMFLOW_HOST_CHECK_DIR", "."))
PYTHON = Path(sys.executable)


def log(name, value):
    with (ROOT / name).open("a") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")


def records(name):
    path = ROOT / name
    return (
        [json.loads(line) for line in path.read_text().splitlines()]
        if path.exists()
        else []
    )


def decode_objects(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from decode_objects(child)
    elif isinstance(value, list):
        for child in value:
            yield from decode_objects(child)
    elif isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (ValueError, RecursionError):
            # Host annotations follow the JSON value, not strings within it.
            text = value.lstrip()
            try:
                parsed, end = json.JSONDecoder().raw_decode(text)
            except (ValueError, RecursionError):
                return
            remainder = text[end:].strip()
            if not remainder:
                return
            while remainder:
                if not remainder.startswith("<system-reminder>"):
                    return
                body, closed, remainder = remainder[
                    len("<system-reminder>") :
                ].partition("</system-reminder>")
                if not closed or "<system-reminder>" in body:
                    return
                remainder = remainder.strip()
        if parsed != value:
            yield from decode_objects(parsed)


def fixture_manager(settings, store, search):
    """Keep product policy selection and replace only Qdrant access."""
    from unittest.mock import patch

    from memflow import plugin_services

    store.supports_hybrid = True
    store.search_hybrid = search
    with (
        patch.object(
            plugin_services,
            "_inspect_collection",
            return_value=({"readable": True, "writable": True, "state": "ready"}, None),
        ),
        patch.object(plugin_services, "_PluginStore", return_value=store),
    ):
        return plugin_services.create_plugin_manager(settings)


def serve(port):
    from dataclasses import replace
    from types import SimpleNamespace

    from starlette.responses import JSONResponse, StreamingResponse

    import memflow.remote_server as product
    from memflow.models import SearchResult
    from memflow.plugin_config import PluginSettings
    from memflow.skills import load_skill
    from tests.fakes import FakeSkillStore

    source = ROOT / "server-source"
    (source / "references").mkdir(parents=True, exist_ok=True)
    (source / "scripts").mkdir(exist_ok=True)
    (source / "empty").mkdir(exist_ok=True)
    (source / "SKILL.md").write_text(
        "---\nname: host-probe\ndescription: PROBE_CATALOG_OK for using bundled references and scripts\n---\n\n"
        "# PROBE_SKILL_BODY\nRead references/note.txt and run scripts/check.sh from the skill root.\n"
    )
    (source / "references/note.txt").write_text("PROBE_REFERENCE_OK\n")
    (source / ".hidden").write_text("hidden\n")
    (source / "asset.bin").write_bytes(bytes(range(256)))
    script = source / "scripts/check.sh"
    script.write_text(
        "#!/bin/sh\ncat references/note.txt\nprintf 'PROBE_SCRIPT_OK\\n'\n"
    )
    script.chmod(0o700)
    record = load_skill(source, user_id="shared-member", trust_state="trusted")
    store = FakeSkillStore()
    store._client = SimpleNamespace(close=lambda: None)
    cases = [
        "success",
        "warm",
        "download_error",
        "corrupt_bundle",
        "download_timeout",
        "hook_timeout",
        "search_error",
        "helper_unavailable",
        "lifecycle",
        "independent",
    ]
    for case in cases:
        store.add(replace(record, id="probe:" + case))

    def search(query, **kwargs):
        assert kwargs["mode"] == "hybrid"
        match = re.search(r"case=([a-z_]+)", query)
        case = match.group(1) if match else "success"
        log("server-events.jsonl", {"event": "search", "case": case})
        if case == "search_error":
            raise RuntimeError("Fixture retrieval failure")
        return (
            [SearchResult(skill=store.get("probe:" + case), score=0.9, rrf_fused=True)]
            if case in cases
            else []
        )

    settings = product.RemoteSettings(
        PluginSettings.from_values(
            {
                "search_mode": "hybrid",
                "qdrant_url": "http://unused",
                "embedding_base_url": "http://unused/v1",
                "embedding_model": "fixture",
                "embedding_dimensions": "3",
            }
        ),
        port=port,
    )
    manager = fixture_manager(settings.backend, store, search)
    product.create_plugin_manager = lambda settings: manager
    mcp = product.create_server(settings)
    route = next(
        route for route in mcp._custom_starlette_routes if route.path == "/bundles"
    )
    original = route.endpoint

    async def fault_download(request):
        case = request.query_params["skill_id"].split(":")[-1]
        log("server-events.jsonl", {"event": "download", "case": case})
        if case == "download_error":
            return JSONResponse({"error": "fixture"}, status_code=503)
        if case == "download_timeout":
            await asyncio.sleep(4)
        response = await original(request)
        if case == "corrupt_bundle":
            payload = json.loads(response.body)
            payload["bundle"]["files"][-1]["data"] = "AAAA"
            return JSONResponse(payload)
        return response

    # Replace only this test route, leaving the product MCP and normal bundle
    # delivery unchanged. Starlette builds an ASGI app from the endpoint.
    from starlette.routing import Route

    mcp._custom_starlette_routes.remove(route)
    mcp._custom_starlette_routes.append(
        Route("/bundles", fault_download, methods=["GET"])
    )

    @mcp.custom_route("/health", methods=["GET"])
    async def health(request):
        return JSONResponse({"ready": True})

    @mcp.custom_route("/v1/messages/count_tokens", methods=["POST"])
    async def count_tokens(request):
        return JSONResponse({"input_tokens": 500})

    @mcp.custom_route("/v1/messages", methods=["POST"])
    async def messages(request):
        body = await request.json()
        messages = body.get("messages", [])
        serialized = json.dumps(messages)
        matches = re.findall(r"MEMFLOW_HOST_PROBE case=([a-z_]+)", serialized)
        case = matches[-1] if matches else "auxiliary"
        log(
            "model-requests.jsonl",
            {
                "case": case,
                "messages": messages,
                "time": time.time(),
                "tool_names": [t.get("name") for t in body.get("tools", [])],
            },
        )
        used = [
            block
            for message in messages
            if message.get("role") == "assistant"
            for block in message.get("content", [])
            if isinstance(block, dict) and block.get("type") == "tool_use"
        ]
        result_objects = [
            obj
            for message in messages
            if message.get("role") == "user"
            for obj in decode_objects(message.get("content"))
        ]
        restored = next((o for o in result_objects if o.get("skill_root")), None)
        tool_names = [t.get("name", "") for t in body.get("tools", [])]
        remote_tool = next((n for n in tool_names if n.endswith("__read_skill")), None)
        if case in {"auxiliary", "resume"}:
            content = [{"type": "text", "text": "Fixture response."}]
        elif case == "local":
            content = (
                [
                    {
                        "type": "tool_use",
                        "id": "toolu_probe_status",
                        "name": "mcp__plugin_memflow-local_memflow__status",
                        "input": {},
                    }
                ]
                if not used
                else [{"type": "text", "text": "LOCAL_STATUS_COMPLETE"}]
            )
        elif not used and remote_tool:
            content = [
                {
                    "type": "tool_use",
                    "id": "toolu_probe_skill",
                    "name": remote_tool,
                    "input": {"skill_id": "probe:" + case},
                }
            ]
        elif not used:
            content = [{"type": "text", "text": "PROBE_NO_REMOTE_TOOL"}]
        elif not restored:
            content = [{"type": "text", "text": "PROBE_NOT_READY"}]
        elif not any(u["name"] == "Read" for u in used):
            content = [
                {
                    "type": "tool_use",
                    "id": "toolu_probe_file",
                    "name": "Read",
                    "input": {
                        "file_path": restored["skill_root"] + "/references/note.txt"
                    },
                }
            ]
        elif not any(u["name"] == "Bash" for u in used):
            content = [
                {
                    "type": "tool_use",
                    "id": "toolu_probe_script",
                    "name": "Bash",
                    "input": {
                        "command": "cd "
                        + shlex.quote(restored["skill_root"])
                        + " && ./scripts/check.sh",
                        "description": "Run the isolated restored fixture script",
                    },
                }
            ]
        else:
            content = [{"type": "text", "text": "PROBE_SEQUENCE_COMPLETE"}]
        stop = "tool_use" if content[0]["type"] == "tool_use" else "end_turn"
        message = {
            "id": "msg_probe_" + str(time.time_ns()),
            "type": "message",
            "role": "assistant",
            "model": body.get("model", "claude-sonnet-4-6"),
            "content": content,
            "stop_reason": stop,
            "stop_sequence": None,
            "usage": {"input_tokens": 500, "output_tokens": 30},
        }
        if not body.get("stream"):
            return JSONResponse(message)

        async def events():
            def event(kind, data):
                return "event: " + kind + "\ndata: " + json.dumps(data) + "\n\n"

            yield event(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        **message,
                        "content": [],
                        "stop_reason": None,
                        "usage": {"input_tokens": 500, "output_tokens": 0},
                    },
                },
            )
            for index, block in enumerate(content):
                if block["type"] == "tool_use":
                    start = {**block, "input": {}}
                    delta = {
                        "type": "input_json_delta",
                        "partial_json": json.dumps(block["input"]),
                    }
                else:
                    start = {"type": "text", "text": ""}
                    delta = {"type": "text_delta", "text": block["text"]}
                yield event(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": index,
                        "content_block": start,
                    },
                )
                yield event(
                    "content_block_delta",
                    {"type": "content_block_delta", "index": index, "delta": delta},
                )
                yield event(
                    "content_block_stop", {"type": "content_block_stop", "index": index}
                )
            yield event(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop, "stop_sequence": None},
                    "usage": {"output_tokens": 30},
                },
            )
            yield event("message_stop", {"type": "message_stop"})

        return StreamingResponse(events(), media_type="text/event-stream")

    original_retrieve = mcp._tool_manager._tools["retrieve_context"].fn

    async def observed_retrieve(
        prompt: str, cwd: str = "", include_scores: bool = False
    ):
        observation = {"prompt": prompt, "include_scores": include_scores}
        try:
            result = await original_retrieve(prompt, cwd, include_scores)
            observation["response"] = json.loads(result)
            return result
        except Exception:
            observation["error"] = "retrieval_failed"
            raise
        finally:
            log("retrieval-responses.jsonl", observation)

    mcp._tool_manager._tools["retrieve_context"].fn = observed_retrieve
    mcp.run(transport="streamable-http")


def hook():
    payload = json.load(sys.stdin)
    case = os.environ["PROBE_CASE"]
    event = payload["hook_event_name"]
    client = ROOT / "runs" / case
    data = Path(os.environ["CLAUDE_PLUGIN_DATA"])
    log(
        "hook-events.jsonl",
        {
            "case": case,
            "event": event,
            "input": payload,
            "time": time.time(),
            "pid": os.environ.get("CLAUDE_PID"),
            "data": str(data),
        },
    )
    if case == "hook_timeout" and event == "PostToolUse":
        time.sleep(31)
    # The host expands the original product command before invoking this observer.
    command = sys.argv[2:]
    local = case == "local" or case.startswith("local_")
    assert command[command.index("--profile") + 1] == ("local" if local else "remote")
    if local:
        assert os.environ["CLAUDE_PLUGIN_OPTION_QDRANT_URL"] == "http://127.0.0.1:1"
    else:
        assert (
            os.environ["CLAUDE_PLUGIN_OPTION_SERVICE_URL"]
            == os.environ["ANTHROPIC_BASE_URL"]
        )
    if event == "PostToolUse" and case == "helper_unavailable":
        command += ["--data", str(client / "unavailable-data")]
    if case == "retrieval_unavailable" and event == "UserPromptSubmit":
        command += ["--data", str(client / "unavailable-data")]
    if (
        case.startswith("local_")
        and event == "UserPromptSubmit"
        and case != "local_unavailable"
    ):
        # Replace only the backend factory; run packaged hook code with the
        # interpreter prepared by the unmodified SessionStart launcher.
        plugin_root = Path(os.environ["CLAUDE_PLUGIN_ROOT"])
        identity = (plugin_root / "plugin-runtime-id.txt").read_text().strip()
        interpreter = next((data / "runtimes" / identity).glob("*/venv/bin/python"))
        command = [
            str(interpreter),
            str(Path(__file__)),
            "--local-hook",
            str(plugin_root),
        ]
    if local and case == "local_unavailable" and event == "UserPromptSubmit":
        command += ["--data", str(client / "unavailable-data")]
    started = time.monotonic()
    completed = subprocess.run(
        command,
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        env=os.environ,
        timeout=605,
    )
    output = json.loads(completed.stdout) if completed.stdout.strip() else {}
    log(
        "hook-results.jsonl",
        {
            "case": case,
            "event": event,
            "input": payload,
            "time": time.time(),
            "result": output,
            "returncode": completed.returncode,
            "seconds": time.monotonic() - started,
            "stderr": completed.stderr,
            "pid": os.environ.get("CLAUDE_PID"),
        },
    )
    if event == "PostToolUse" and not local:
        restored = next(
            (o for o in decode_objects(output) if o.get("skill_root")), None
        )
        if restored:
            root = Path(restored["skill_root"])
            log(
                "restores.jsonl",
                {
                    "case": case,
                    "root": str(root),
                    "pid": os.environ.get("CLAUDE_PID"),
                    "session": payload["session_id"],
                    "binary_exact": (root / "asset.bin").read_bytes()
                    == bytes(range(256)),
                    "hidden_file": (root / ".hidden").is_file(),
                    "empty_directory": (root / "empty").is_dir(),
                    "executable": os.access(root / "scripts/check.sh", os.X_OK),
                },
            )
            from memflow.claude_session_state import ClaudeSessionStateStore

            history = ClaudeSessionStateStore(data / "remote-sessions").load(
                payload["session_id"]
            )
            assert restored["id"] in history.state.skill_reads
            (client / "successful-reads.json").write_text(
                json.dumps({"skill_id": restored["id"]})
            )
    if event == "SessionEnd":
        own = [
            r
            for r in records("restores.jsonl")
            if r["pid"] == os.environ.get("CLAUDE_PID")
        ]
        log(
            "cleanup.jsonl",
            {
                "case": case,
                "input": payload,
                "pid": os.environ.get("CLAUDE_PID"),
                "owned_roots_exist": [Path(r["root"]).exists() for r in own],
            },
        )
    sys.stderr.write(completed.stderr)
    sys.stdout.write(completed.stdout)


def environment(port, case):
    client = ROOT / "runs" / case
    client.mkdir(parents=True, exist_ok=True)
    (client / "work").mkdir(exist_ok=True)
    config = ROOT / "config"
    config.mkdir(exist_ok=True)
    settings_path = config / "settings.json"
    settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
    local = case == "local" or case.startswith("local_")
    settings["enabledPlugins"] = {
        "memflow@memflow-plugins": not local,
        "memflow-local@memflow-plugins": local,
    }
    if "pluginConfigs" in settings:
        name = "memflow-local" if local else "memflow"
        settings["pluginConfigs"][name + "@memflow-plugins"]["options"]["debug"] = (
            case not in {"warm", "local_off"}
        )
    settings_path.write_text(json.dumps(settings))
    env = dict(os.environ)
    env.update(
        {
            "CLAUDE_CONFIG_DIR": str(config),
            "ANTHROPIC_API_KEY": "synthetic-local-fixture-key",
            "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{port}",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "DISABLE_AUTOUPDATER": "1",
            "ENABLE_TOOL_SEARCH": "false",
            "PROBE_CASE": case,
            "PYTHONDONTWRITEBYTECODE": "1",
            "XDG_STATE_HOME": str(ROOT / "debug-state"),
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": f"url.{(ROOT / 'origin').as_uri()}.insteadOf",
            "GIT_CONFIG_VALUE_0": "https://memflow-fixture.invalid/repository.git",
        }
    )
    return client, env


def run_case(port, case, resume=None):
    client, env = environment(port, case)
    command = [
        "claude",
        "-p",
        "MEMFLOW_HOST_PROBE case=" + case,
        "--setting-sources",
        "user",
        "--tools",
        "Read,Bash",
        "--allowedTools",
        "Read",
        "Bash",
        (
            "mcp__plugin_memflow-local_memflow__read_skill"
            if case.startswith("local_")
            else "mcp__plugin_memflow_memflow__read_skill"
        ),
        "--permission-mode",
        "dontAsk",
        "--model",
        "claude-sonnet-4-6",
        "--output-format",
        "stream-json",
        "--verbose",
        "--include-hook-events",
        "--debug-file",
        str(client / "debug.log"),
        "--system-prompt",
        "You are running an isolated deterministic integration fixture.",
    ]
    if resume:
        command += ["--resume", resume]
    start = time.monotonic()
    with (
        (client / "stdout.jsonl").open("w") as out,
        (client / "stderr.log").open("w") as err,
    ):
        completed = subprocess.run(
            command, env=env, cwd=ROOT / "work", stdout=out, stderr=err, timeout=660
        )
    assert completed.returncode == 0, (case, client / "stderr.log")
    log(
        "case-results.jsonl",
        {"case": case, "seconds": round(time.monotonic() - start, 2)},
    )
    print(case, "execution completed; verification pending", flush=True)
    rows = [
        json.loads(line) for line in (client / "stdout.jsonl").read_text().splitlines()
    ]
    return next(row["session_id"] for row in rows if row.get("session_id"))


def run_resume(port, session):
    # Download events identify the requested skill, not the current scenario.
    # Count every download across this isolated sequential resume phase so a
    # historical probe:success reread cannot hide under its original case name.
    before = sum(row["event"] == "download" for row in records("server-events.jsonl"))
    run_case(port, "resume", resume=session)
    after = sum(row["event"] == "download" for row in records("server-events.jsonl"))
    log("resume-downloads.jsonl", {"before": before, "after": after})
    assert before == after, "Resume downloaded historical skills automatically"


def verify(*, system_certs=False):
    requests = records("model-requests.jsonl")
    restores = records("restores.jsonl")
    data_roots = []
    for case, name, skills in (
        ("success", "memflow", {"catalog", "list", "status"}),
        ("local", "memflow-local", {"add", "catalog", "list", "status", "sync"}),
    ):
        rows = [
            json.loads(line)
            for line in (ROOT / "runs" / case / "stdout.jsonl").read_text().splitlines()
        ]
        initialization = next(row for row in rows if row.get("subtype") == "init")
        assert {
            command
            for command in initialization["slash_commands"]
            if command.startswith("memflow")
        } == {f"{name}:{skill}" for skill in skills}
        assert [
            plugin["name"]
            for plugin in initialization["plugins"]
            if not (
                isinstance(plugin.get("source"), str)
                and plugin["source"].endswith("@builtin")
            )
        ] == [name]
        data = ROOT / "config/plugins/data" / (name + "-memflow-plugins")
        states = list(data.glob("runtimes/*/*/state.json"))
        assert len(states) == 1
        assert json.loads(states[0].read_text())["state"] == "published"
        data_roots.append(data)
    assert data_roots[0] != data_roots[1]
    summaries = []
    for case in [
        "success",
        "warm",
        "download_error",
        "corrupt_bundle",
        "download_timeout",
        "hook_timeout",
        "search_error",
        "helper_unavailable",
    ]:
        messages = [r for r in requests if r["case"] == case]
        assert messages, ("no model requests", case)
        first, last = (
            json.dumps(messages[0]["messages"]),
            json.dumps(messages[-1]["messages"]),
        )
        ready = case in {"success", "warm", "search_error"}
        assert ("PROBE_CATALOG_OK" in first) == (case != "search_error"), case
        assert "PROBE_SKILL_BODY" not in first, case
        assert ("PROBE_SKILL_BODY" in last) == ready, case
        assert ("PROBE_REFERENCE_OK" in last) == ready, case
        assert ("PROBE_SCRIPT_OK" in last) == ready, case
        assert (ROOT / "runs" / case / "successful-reads.json").exists() == ready, case
        if ready:
            # Earlier success markers must not hide a failed tool result.
            for message in messages[-1]["messages"]:
                content = message.get("content")
                if not isinstance(content, list):
                    continue
                for block in content:
                    if (
                        not isinstance(block, dict)
                        or block.get("type") != "tool_result"
                    ):
                        continue
                    result_content = block.get("content")
                    if isinstance(result_content, str):
                        result_content = [{"type": "text", "text": result_content}]
                    if not isinstance(result_content, list):
                        continue
                    for item in result_content:
                        if not isinstance(item, dict) or item.get("type") != "text":
                            continue
                        result = next(decode_objects(item.get("text")), {})
                        assert result.get("status") not in {
                            "local_restore_failed",
                            "requires_local_restore",
                        }, case
            entry = next(r for r in restores if r["case"] == case)
            assert all(
                entry[k]
                for k in [
                    "binary_exact",
                    "hidden_file",
                    "empty_directory",
                    "executable",
                ]
            ), case
            assert not Path(entry["root"]).exists(), case
            assert "download_path" not in last, case
        else:
            assert not any(
                o.get("skill_root")
                for message in messages[-1]["messages"]
                for o in decode_objects(message.get("content"))
            ), case
            assert (
                "requires_local_restore"
                if case == "hook_timeout"
                else "local_restore_failed"
            ) in last, case
        summaries.append({"case": case, "passed": True})
    resumed = [r for r in requests if r["case"] == "resume"]
    assert resumed and "expired" in json.dumps(resumed[0]["messages"])
    resume_downloads = records("resume-downloads.jsonl")
    assert resume_downloads and all(
        row["before"] == row["after"] for row in resume_downloads
    ), "Resume downloaded historical skills automatically"
    assert not any(row["case"] == "resume" for row in restores)
    starts = [
        r
        for r in records("hook-results.jsonl")
        if r["case"] == "success" and r["event"] == "SessionStart"
    ]
    assert starts and starts[0]["time"] < next(
        r["time"] for r in requests if r["case"] == "success"
    )
    report = {
        "claude_version": subprocess.check_output(
            ["claude", "--version"], text=True
        ).strip(),
        "model": "deterministic fixture",
        "backend": "fixture store",
        "real_model": False,
        "install_system_certs": system_certs,
        "cases": summaries,
        "cold_start_ready_before_first_request": True,
        "resume_guidance_without_download": True,
        "lifecycle": records("lifecycle.jsonl"),
        "local_namespace_verified": True,
        "marketplace_roots_verified": True,
        "marketplace_source": "git",
        "saved_remote_and_local_configuration_verified": True,
        "profile_skills_and_private_runtimes_verified": True,
        "debug": json.loads((ROOT / "debug-verification.json").read_text()),
    }
    (ROOT / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    print("All host checks passed; verification.json written", flush=True)


def run_lifecycle(port):
    import pty
    import select

    config = ROOT / "config"
    global_config = config / ".claude.json"
    values = json.loads(global_config.read_text()) if global_config.exists() else {}
    values.update(
        {
            "hasCompletedOnboarding": True,
            "theme": "dark",
            "projects": {str(ROOT / "work"): {"hasTrustDialogAccepted": True}},
            "customApiKeyResponses": {
                "approved": ["synthetic-local-fixture-key"[-20:]],
                "rejected": [],
            },
        }
    )
    global_config.write_text(json.dumps(values))
    running = []

    class Host:
        def __init__(self, case):
            self.case = case
            client, env = environment(port, case)
            self.log = (client / "terminal.log").open("wb")
            self.master, slave = pty.openpty()
            self.process = subprocess.Popen(
                [
                    "claude",
                    "--setting-sources",
                    "user",
                    "--tools",
                    "Read,Bash",
                    "--allowedTools",
                    "Read",
                    "Bash",
                    "mcp__plugin_memflow_memflow__read_skill",
                    "--permission-mode",
                    "dontAsk",
                    "--model",
                    "claude-sonnet-4-6",
                    "--system-prompt",
                    "You are running an isolated deterministic integration fixture.",
                ],
                env=env,
                cwd=ROOT / "work",
                stdin=slave,
                stdout=slave,
                stderr=slave,
                start_new_session=True,
            )
            os.close(slave)
            running.append(self)

        def wait(self, predicate, timeout=90):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if select.select([self.master], [], [], 0.1)[0]:
                    try:
                        self.log.write(os.read(self.master, 65536))
                        self.log.flush()
                    except OSError:
                        pass
                if predicate():
                    return
                if self.process.poll() is not None:
                    raise AssertionError(
                        (self.case, "host exited", self.process.returncode)
                    )
            raise AssertionError((self.case, "lifecycle wait timed out"))

        def send(self, text):
            os.write(self.master, text.encode() + b"\r")

        def starts(self, source):
            return [
                row
                for row in records("hook-results.jsonl")
                if row["case"] == self.case
                and row["event"] == "SessionStart"
                and row["pid"] == str(self.process.pid)
                and row["input"].get("source") == source
            ]

        def roots(self):
            return [
                row
                for row in records("restores.jsonl")
                if row["pid"] == str(self.process.pid)
            ]

        def task(self):
            previous = len(self.roots())
            self.send("MEMFLOW_HOST_PROBE case=" + self.case)
            self.wait(lambda: len(self.roots()) > previous)
            self.wait(
                lambda: any(
                    "PROBE_SCRIPT_OK" in json.dumps(row["messages"])
                    for row in records("model-requests.jsonl")
                    if row["case"] == self.case
                )
            )
            # Allow the terminal to render the fixture's completed final response.
            deadline = time.monotonic() + 0.5
            self.wait(lambda: time.monotonic() >= deadline)

        def close(self):
            self.send("/exit")
            self.wait(lambda: self.process.poll() is not None, timeout=15)
            self.log.close()
            os.close(self.master)

    try:
        independent = Host("independent")
        independent.wait(lambda: independent.starts("startup"))
        independent.task()
        active = Host("lifecycle")
        active.wait(lambda: active.starts("startup"))
        active.task()
        before = active.roots()[0]
        active.send("/compact")
        active.wait(lambda: active.starts("compact"))
        assert Path(before["root"]).exists()
        assert "probe:lifecycle" in json.dumps(active.starts("compact")[-1]["result"])
        active.send("/clear")
        active.wait(lambda: active.starts("clear"))
        cleared = active.starts("clear")[-1]
        assert before["session"] != cleared["input"]["session_id"]
        assert before["pid"] == cleared["pid"] == str(active.process.pid)
        assert Path(before["root"]).exists()
        from memflow.claude_session_state import ClaudeSessionStateStore

        data = Path(
            next(
                row["data"]
                for row in records("hook-events.jsonl")
                if row["case"] == "lifecycle"
            )
        )
        assert (
            not ClaudeSessionStateStore(data / "remote-sessions")
            .load(before["session"])
            .state.skill_reads
        )
        active.task()
        assert len(active.roots()) == 2
        active.close()
        assert all(not Path(row["root"]).exists() for row in active.roots())
        assert all(Path(row["root"]).exists() for row in independent.roots())
        independent.close()
        assert all(not Path(row["root"]).exists() for row in independent.roots())
        log(
            "lifecycle.jsonl",
            {
                "clear_retains_files": True,
                "compact_retains_files": True,
                "clear_changes_conversation_only": True,
                "clear_resets_history": True,
                "exit_cleans_before_and_after_clear": True,
                "independent_execution_preserved": True,
            },
        )
        print("lifecycle and independent execution completed", flush=True)
    finally:
        for host in running:
            if host.process.poll() is None:
                host.process.terminate()
                host.process.wait(timeout=10)


def check_local_namespace(port):
    client, env = environment(port, "local")
    with (
        (client / "stdout.jsonl").open("w") as out,
        (client / "stderr.log").open("w") as err,
    ):
        process = subprocess.run(
            [
                "claude",
                "-p",
                "MEMFLOW_HOST_PROBE case=local",
                "--setting-sources",
                "user",
                "--tools",
                "Read,Bash",
                "--allowedTools",
                "mcp__plugin_memflow-local_memflow__status",
                "--permission-mode",
                "dontAsk",
                "--model",
                "claude-sonnet-4-6",
                "--output-format",
                "stream-json",
                "--verbose",
            ],
            env=env,
            cwd=ROOT / "work",
            stdout=out,
            stderr=err,
            timeout=660,
        )
    assert process.returncode == 0
    requests = [
        row for row in records("model-requests.jsonl") if row["case"] == "local"
    ]
    assert requests
    assert "mcp__plugin_memflow-local_memflow__read_skill" in requests[0]["tool_names"]
    assert "mcp__plugin_memflow_memflow__read_skill" not in requests[0]["tool_names"]
    assert any(
        value.get("configuration") == "valid" and value.get("search_mode") == "hybrid"
        for value in decode_objects(requests[-1]["messages"])
    ), "Local MCP did not receive its saved configuration"
    print("local plugin namespace and saved configuration completed", flush=True)


def check_marketplace_installation(port, *, system_certs=False):
    origin = ROOT / "origin"
    origin.mkdir()
    tracked = subprocess.check_output(
        ["git", "-C", str(REPO), "ls-files", "-z"], text=True
    ).split("\0")
    for name in filter(None, tracked):
        source = REPO / name
        if source.is_file():
            target = origin / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    path = origin / ".claude-plugin/marketplace.json"
    market = json.loads(path.read_text())
    observer = (
        shlex.quote(str(PYTHON)) + " " + shlex.quote(str(Path(__file__))) + " --hook "
    )
    for plugin in market["plugins"]:
        for groups in plugin["hooks"].values():
            for group in groups:
                for hook in group["hooks"]:
                    if hook["type"] == "command":
                        hook["command"] = observer + hook["command"]
    path.write_text(json.dumps(market, indent=2) + "\n")
    mcp_path = origin / "plugins/memflow-local/mcp.json"
    mcp = json.loads(mcp_path.read_text())
    server = mcp["mcpServers"]["memflow"]
    server["args"] = [str(Path(__file__)), "--mcp", server["command"], *server["args"]]
    server["command"] = str(PYTHON)
    mcp_path.write_text(json.dumps(mcp, indent=2) + "\n")
    for arguments in (
        ["init", "--quiet"],
        ["add", "."],
        [
            "-c",
            "user.name=MemFlow fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--quiet",
            "-m",
            "Fixture snapshot",
        ],
    ):
        subprocess.run(
            ["git", "-C", str(origin), *arguments], check=True, capture_output=True
        )
    _, env = environment(port, "installation")
    commands = [
        ["marketplace", "add", "https://memflow-fixture.invalid/repository.git"],
        [
            "install",
            "memflow@memflow-plugins",
            "--scope",
            "user",
            "--config",
            f"service_url=http://127.0.0.1:{port}",
        ],
        [
            "install",
            "memflow-local@memflow-plugins",
            "--scope",
            "user",
            "--config",
            "qdrant_url=http://127.0.0.1:1",
            "--config",
            "search_mode=hybrid",
            "--config",
            "embedding_base_url=http://127.0.0.1:1/v1",
            "--config",
            "embedding_model=fixture",
            "--config",
            "embedding_dimensions=3",
        ],
    ]
    for arguments in commands:
        if system_certs and arguments[0] == "install":
            arguments += ["--config", "install_system_certs=true"]
        result = subprocess.run(
            ["claude", "plugin", *arguments],
            env=env,
            cwd=ROOT / "work",
            text=True,
            capture_output=True,
            timeout=60,
        )
        assert result.returncode == 0, (arguments, result.stderr, result.stdout)
    config = ROOT / "config"
    installed = json.loads((config / "plugins/installed_plugins.json").read_text())[
        "plugins"
    ]
    roots = []
    for name in ("memflow", "memflow-local"):
        root = Path(installed[name + "@memflow-plugins"][0]["installPath"])
        assert root.is_relative_to(config / "plugins/cache/memflow-plugins"), root
        assert root != origin
        roots.append(root)
        assert not (root / ".claude-plugin/plugin.json").exists()
        assert not (root / ".git").exists()
        assert (
            json.loads((root / ".claude-plugin/marketplace.json").read_text()) == market
        )
        for relative in (
            "memflow/remote_client.py",
            "memflow/mcp_server.py",
            "uv.lock",
            "scripts/plugin-runtime.sh",
            f"plugins/{name}/mcp.json",
            f"plugins/{name}/skills/status/SKILL.md",
        ):
            assert (root / relative).read_bytes() == (origin / relative).read_bytes()
        subprocess.run(
            [
                str(PYTHON),
                str(root / "scripts/plugin-bootstrap.py"),
                "check-identity",
                "--root",
                str(root),
            ],
            check=True,
        )
    assert roots[0] != roots[1]
    log(
        "marketplace.jsonl",
        {"installed_roots": [str(root) for root in roots], "source": "git"},
    )
    print("Git marketplace installation roots verified", flush=True)


def local_backend(transport):
    from dataclasses import replace

    from memflow.models import SearchResult
    from memflow.plugin_config import PluginSettings
    from memflow.skills import load_skill
    from tests.fakes import FakeSkillStore

    case = os.environ["PROBE_CASE"]
    store = FakeSkillStore()
    record = replace(
        load_skill(ROOT / "server-source", trust_state="trusted"), id="probe:" + case
    )
    store.add(record)

    def search(query, **kwargs):
        assert kwargs["mode"] == "hybrid"
        log("local-searches.jsonl", {"case": case, "query": query})
        if case == "local_error":
            raise RuntimeError("Fixture retrieval failure")
        return (
            [] if case == "local_empty" else [SearchResult(record, 0.9, rrf_fused=True)]
        )

    return fixture_manager(PluginSettings.from_environment(transport), store, search)


def local_fixture(mcp_mode, plugin_root):
    sys.path.insert(0, plugin_root)
    if mcp_mode:
        import memflow.mcp_server as product

        product._get_manager = lambda: local_backend("mcp")
        product.main()
    else:
        from memflow.claude_hook import main

        main([], manager_factory=lambda _: local_backend("hook"))


def mcp():
    command = sys.argv[2:]
    assert command[command.index("--profile") + 1] == "local"
    if not os.environ["PROBE_CASE"].startswith("local_"):
        os.execvp(command[0], command)
    # Prepare the installed private interpreter before replacing only its backend.
    subprocess.run(
        [*command[:2], "ensure", "--profile", "local"],
        check=True,
        stdout=sys.stderr,
        timeout=605,
    )
    root = Path(os.environ["CLAUDE_PLUGIN_ROOT"])
    data = Path(os.environ["CLAUDE_PLUGIN_DATA"])
    identity = (root / "plugin-runtime-id.txt").read_text().strip()
    interpreter = next((data / "runtimes" / identity).glob("*/venv/bin/python"))
    os.execv(
        str(interpreter),
        [str(interpreter), str(Path(__file__)), "--local-mcp", str(root)],
    )


def check_debug_local(port):
    session = run_case(port, "local_on")
    for case in ("local_off", "local_empty", "local_error", "local_unavailable"):
        run_case(port, case)
    run_case(port, "local_resume", resume=session)


def verify_debug():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "debug_analyzer", REPO / "scripts/analyze-debug-log.py"
    )
    analyzer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analyzer)
    logs = analyzer.load(ROOT / "debug-state/memflow/debug")
    results = records("hook-results.jsonl")
    models = records("model-requests.jsonl")
    checks = []
    for case in (
        "success",
        "warm",
        "search_error",
        "resume",
        "retrieval_unavailable",
        "local_on",
        "local_off",
        "local_empty",
        "local_error",
        "local_unavailable",
        "local_resume",
    ):
        prompt = next(
            row
            for row in results
            if row["case"] == case and row["event"] == "UserPromptSubmit"
        )
        host = prompt["input"]
        assert host.get("prompt_id"), case
        observed = [
            row
            for row in logs
            if row["session_id"] == host["session_id"]
            and row["prompt_id"] == host["prompt_id"]
        ]
        enabled = case not in {"warm", "local_off"}
        unavailable = case in {"retrieval_unavailable", "local_unavailable"}
        assert any(row["event"] == "prompt" for row in observed) == (
            enabled and not unavailable
        ), case
        output = (
            prompt["result"].get("hookSpecificOutput", {}).get("additionalContext", "")
        )
        if enabled and not unavailable:
            if case in {"search_error", "local_error"}:
                assert not output and not any(
                    row["event"] == "catalog" for row in observed
                ), case
                failure = next(
                    row for row in observed if row["event"] == "catalog_unavailable"
                )
                assert failure["reason"] == "retrieval_failed", case
            else:
                catalog = next(row for row in observed if row["event"] == "catalog")
                assert catalog["text"] == output and catalog["metadata_complete"], case
                if catalog["skills"]:
                    assert catalog["score_kind"] == "hybrid_retrieval_score", case
            assert (
                next(row for row in observed if row["event"] == "prompt")["prompt"]
                == host["prompt"]
            )
            assert "PROBE_SKILL_BODY" not in json.dumps(observed), case
        first = next(row for row in models if row["case"] == case)
        if output:
            assert output in json.dumps(first["messages"], ensure_ascii=False).replace(
                "\\n", "\n"
            ).replace('\\"', '"'), case
        elif case in {
            "search_error",
            "retrieval_unavailable",
            "local_empty",
            "local_error",
            "local_unavailable",
        }:
            assert "PROBE_CATALOG_OK" not in json.dumps(first["messages"]), case
        pre = [
            row
            for row in results
            if row["case"] == case and row["event"] == "PreToolUse"
        ]
        if case not in {"resume", "local_resume"}:
            assert pre, case
        if pre:
            assert all(
                row["input"].get("prompt_id") == host["prompt_id"] for row in pre
            ), case
            calls = [
                row
                for row in logs
                if row["event"] == "read_skill_called"
                and row["session_id"] == host["session_id"]
                and row["prompt_id"] == host["prompt_id"]
            ]
            assert len(calls) == (len(pre) if enabled else 0), case
            assert all(call["tool_use_id"] for call in calls), case
        if not case.startswith("local_"):
            responses = [
                row
                for row in records("retrieval-responses.jsonl")
                if row["prompt"] == host["prompt"]
            ]
            assert len(responses) == (0 if unavailable else 1), case
            if responses:
                assert responses[0]["include_scores"] == enabled
                if case == "search_error":
                    assert responses[0]["error"] == "retrieval_failed"
                else:
                    assert ("skills" in responses[0]["response"]) == enabled
        else:
            searches = [
                row for row in records("local-searches.jsonl") if row["case"] == case
            ]
            assert len(searches) == (0 if unavailable else 1), case
        assert prompt["seconds"] < 10, case
        checks.append(
            {"case": case, "seconds": round(prompt["seconds"], 3), "passed": True}
        )
    rendered = analyzer.render(logs)
    assert "called later -> Prompt" in rendered
    # Resume keeps the host session and its original JSONL file.
    for original, resumed in (("success", "resume"), ("local_on", "local_resume")):
        ids = [
            next(
                row["input"]["session_id"]
                for row in results
                if row["case"] == case and row["event"] == "UserPromptSubmit"
            )
            for case in (original, resumed)
        ]
        assert ids[0] == ids[1]
    (ROOT / "debug-analysis.txt").write_text(rendered)
    (ROOT / "debug-verification.json").write_text(json.dumps(checks, indent=2) + "\n")


def run(*, system_certs=False):
    global ROOT
    ROOT = Path(tempfile.mkdtemp(prefix="memflow-product-host-"))
    os.environ["MEMFLOW_HOST_CHECK_DIR"] = str(ROOT)
    (ROOT / "work").mkdir()
    print("Artifacts:", ROOT, flush=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with (ROOT / "server.log").open("w") as logfile:
        service = subprocess.Popen(
            [str(PYTHON), str(Path(__file__)), "--serve", str(port)],
            env=os.environ,
            stdout=logfile,
            stderr=logfile,
        )
        try:
            for _ in range(200):
                if service.poll() is not None:
                    raise RuntimeError("Fixture server exited")
                try:
                    urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/health", timeout=0.1
                    ).close()
                    break
                except OSError:
                    time.sleep(0.05)
            check_marketplace_installation(port, system_certs=system_certs)
            session = run_case(port, "success")
            for case in [
                "warm",
                "download_error",
                "corrupt_bundle",
                "download_timeout",
                "hook_timeout",
                "search_error",
                "helper_unavailable",
            ]:
                run_case(port, case)
            run_resume(port, session)
            run_lifecycle(port)
            check_local_namespace(port)
            run_case(port, "retrieval_unavailable")
            check_debug_local(port)
            verify_debug()
            verify(system_certs=system_certs)
        finally:
            service.terminate()
            service.wait(timeout=10)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--serve":
        serve(int(sys.argv[2]))
    elif len(sys.argv) > 1 and sys.argv[1] in {"--local-hook", "--local-mcp"}:
        local_fixture(sys.argv[1] == "--local-mcp", sys.argv[2])
    elif len(sys.argv) > 1 and sys.argv[1] == "--mcp":
        mcp()
    elif len(sys.argv) > 1 and sys.argv[1] == "--hook":
        hook()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument(
            "--system-certs",
            action="store_true",
            help="use system certificate roots for both plugins' runtime downloads",
        )
        args = parser.parse_args()
        run(system_certs=args.system_certs)
