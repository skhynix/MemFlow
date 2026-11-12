#!/usr/bin/env python3
# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Release smoke: independent cold and uv-free warm plugin installations."""

import argparse
import json
import selectors
import shlex
import shutil
import subprocess
import tempfile
import time
from pathlib import Path


def rpc(process, message, timeout=10):
    process.stdin.write(json.dumps(message) + "\n")
    process.stdin.flush()
    with selectors.DefaultSelector() as selector:
        selector.register(process.stdout, selectors.EVENT_READ)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not selector.select(max(0, deadline - time.monotonic())):
                break
            line = process.stdout.readline()
            if not line:
                raise RuntimeError("MCP exited before its response")
            response = json.loads(line)  # No non-protocol stdout is allowed.
            if response.get("id") == message["id"]:
                return response
    raise RuntimeError("MCP response timed out")


def check(
    root: Path, *, plugin: str, cold_delay: int, system_certs: bool = False
) -> dict:
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv 0.12.24 is required")
    with tempfile.TemporaryDirectory(prefix="memflow-install-") as temporary:
        base = Path(temporary)
        source = base / "cache 'quotes' $(literal) ;"
        source.mkdir()
        tracked = subprocess.check_output(
            ["git", "-C", str(root), "ls-files", "-z"], text=True
        ).split("\0")
        for name in filter(None, tracked):
            path = root / name
            if path.is_file():
                target = source / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
        market = json.loads((source / ".claude-plugin/marketplace.json").read_text())
        entry = next(item for item in market["plugins"] if item["name"] == plugin)
        assert entry["source"] == "./"
        profile = "remote" if plugin == "memflow" else "local"
        binaries = base / "bin"
        binaries.mkdir()
        for name in (
            "cat",
            "uname",
            "date",
            "mkdir",
            "env",
            "ps",
            "awk",
            "sleep",
            "sh",
        ):
            (binaries / name).symlink_to(shutil.which(name))
        wrapper = binaries / "uv"
        wrapper.write_text(
            "#!/bin/sh\n"
            + (
                f'if [ "$1" = run ]; then sleep {cold_delay}; fi\n'
                if cold_delay
                else ""
            )
            + f'exec {shlex.quote(uv)} "$@"\n'
        )
        wrapper.chmod(0o755)
        for path in source.rglob("*"):
            path.chmod(0o555 if path.is_dir() else 0o444)
        source.chmod(0o555)
        data = base / "data 'quotes' $(literal) ;"
        project = base / "project"
        project.mkdir()
        env = {
            "PATH": str(binaries),
            "HOME": str(base / "home"),
            "MEMFLOW_BACKEND": "obsolete",
            "VECTOR_EMBEDDING_API_KEY": "must-not-inherit",
            "UV_SYSTEM_CERTS": "false" if system_certs else "true",
            "UV_NATIVE_TLS": "true",
        }
        launcher = ["/bin/sh", str(source / "scripts/plugin-runtime.sh")]
        paths = ["--profile", profile, "--root", str(source), "--data", str(data)]
        try:
            # Start both entrypoints against empty data, as Claude does. Send
            # initialize while installation is in progress; no repair runs first.
            env["MEMFLOW_PLUGIN_INSTALL_SYSTEM_CERTS"] = (
                "true" if system_certs else "false"
            )
            env["CLAUDE_PLUGIN_OPTION_INSTALL_SYSTEM_CERTS"] = env[
                "MEMFLOW_PLUGIN_INSTALL_SYSTEM_CERTS"
            ]
            startup = subprocess.Popen(
                [*launcher, "hook", "--event", "startup", *paths],
                env=env,
                cwd=project,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                for cold in (True, False):
                    if not cold:
                        wrapper.unlink()  # Warm MCP must not need uv.
                        env.pop("MEMFLOW_PLUGIN_INSTALL_SYSTEM_CERTS")
                        env.pop("CLAUDE_PLUGIN_OPTION_INSTALL_SYSTEM_CERTS")
                    if profile == "local":
                        check_mcp(
                            launcher, paths, project, env, timeout=610 if cold else 10
                        )
                    else:
                        assert startup.wait(timeout=610) == 0
                        check_remote(launcher, paths, project, env)
                assert startup.wait(timeout=610) == 0
            finally:
                if startup.poll() is None:
                    startup.terminate()
                    startup.wait(timeout=10)
            records = list((data / "runtimes").glob("*/*/state.json"))
            assert len(records) == 1
            record = json.loads(records[0].read_text())
            assert record["state"] == "published"
            assert not (source / ".venv").exists()
            assert not (project / ".memflow").exists()
            return record
        finally:
            for path in source.rglob("*"):
                path.chmod(0o755 if path.is_dir() else 0o644)
            source.chmod(0o755)


def check_mcp(launcher, paths, project, env, *, timeout):
    process = subprocess.Popen(
        [*launcher, "mcp", "--prepare", *paths],
        cwd=project,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        initialized = rpc(
            process,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {
                        "name": "memflow-release-smoke",
                        "version": "1",
                    },
                },
            },
            timeout=timeout,
        )
        assert "result" in initialized
        process.stdin.write(
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
        )
        process.stdin.flush()
        listed = rpc(process, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert {tool["name"] for tool in listed["result"]["tools"]} == {
            "read_skill",
            "add_skill",
            "sync_skill",
            "list_skills",
            "status",
            "catalog_status",
            "catalog_apply",
            "catalog_restore",
        }
        status = rpc(
            process,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "status", "arguments": {}},
            },
        )
        assert status["result"]["structuredContent"]["configuration"] == "invalid"
        assert "must-not-inherit" not in json.dumps(status)
    finally:
        process.terminate()
        process.wait(timeout=10)


def check_remote(launcher, paths, project, env):
    # No service configuration or local MCP process is needed for local controls.
    completed = subprocess.run(
        [*launcher, "catalog", *paths, "--catalog-mode", "status"],
        cwd=project,
        env=env,
        text=True,
        capture_output=True,
        timeout=10,
        check=True,
    )
    assert isinstance(json.loads(completed.stdout), dict)
    completed = subprocess.run(
        [*launcher, "hook", *paths],
        cwd=project,
        env=env,
        text=True,
        input=json.dumps(
            {
                "hook_event_name": "SessionStart",
                "source": "clear",
                "session_id": "install-check",
            }
        ),
        capture_output=True,
        timeout=10,
        check=True,
    )
    assert json.loads(completed.stdout) == {}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--cold-delay", type=int, default=31)
    parser.add_argument("--system-certs", action="store_true")
    parser.add_argument(
        "--plugin", choices=("memflow", "memflow-local", "all"), default="all"
    )
    args = parser.parse_args()
    profiles = ("memflow", "memflow-local") if args.plugin == "all" else (args.plugin,)
    for profile in profiles:
        record = check(
            args.root.resolve(),
            plugin=profile,
            cold_delay=args.cold_delay,
            system_certs=args.system_certs,
        )
        print(json.dumps({"plugin": profile, **record}, indent=2), flush=True)
