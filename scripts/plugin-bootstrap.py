#!/usr/bin/env python3
# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Standard-library-only runtime preparation, identity, and readiness checks."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PYTHON_SELECTOR = "3.12"
EXTRAS = ("hybrid",)
RECOVERY = (
    "Close affected Claude sessions, then uninstall/reinstall MemFlow to recreate "
    "plugin data. Retained catalog journals remain available."
)


class RuntimeFailure(RuntimeError):
    pass


def runtime_id(root: Path) -> str:
    digest = hashlib.sha256()
    digest.update(f"python={PYTHON_SELECTOR}\nextras={','.join(EXTRAS)}\n".encode())
    paths = sorted((root / "memflow").rglob("*.py")) + [
        root / "pyproject.toml",
        root / "uv.lock",
        root / "scripts/plugin-bootstrap.py",
        root / "scripts/plugin-runtime.sh",
    ]
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def platform_tag() -> str:
    system = platform.system().lower()
    machine = platform.machine().lower()
    machine = {"aarch64": "arm64", "amd64": "x86_64"}.get(machine, machine)
    if system == "darwin" and machine == "x86_64":
        raise RuntimeFailure("Intel macOS is not supported by the MemFlow plugin.")
    if system not in {"linux", "darwin"} or machine not in {"x86_64", "arm64"}:
        raise RuntimeFailure("Unsupported runtime platform.")
    return f"{system}-{machine}"


def read_identity(root: Path) -> str:
    value = (root / "plugin-runtime-id.txt").read_text().strip()
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise RuntimeFailure("Invalid packaged runtime identity.")
    return value


def atomic_json(path: Path, record: dict) -> None:
    fd, temporary = tempfile.mkstemp(prefix=".state-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(record, handle, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_state(directory: Path) -> dict:
    try:
        record = json.loads((directory / "state.json").read_text())
    except (OSError, ValueError):
        raise RuntimeFailure("Runtime lifecycle is unknown. " + RECOVERY) from None
    if not isinstance(record, dict) or record.get("schema") != 1:
        raise RuntimeFailure("Runtime lifecycle is unknown. " + RECOVERY)
    if record.get("state") not in {"incomplete", "published"}:
        raise RuntimeFailure("Runtime lifecycle is unknown. " + RECOVERY)
    return record


def remaining(deadline: float) -> float:
    seconds = deadline - time.time()
    if seconds <= 0:
        raise RuntimeFailure(
            "Runtime preparation timed out; retry the plugin status command with --repair."
        )
    return seconds


def run_child(
    args: list[str],
    *,
    deadline: float,
    env: dict | None = None,
    stage: str = "Runtime preparation",
) -> str:
    """Reap the whole provisioning process group before a lock can be released."""
    try:
        process = subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
            start_new_session=True,
            text=True,
        )
    except OSError as exc:
        raise RuntimeFailure(
            f"{stage} could not start (OS error {exc.errno}); "
            "check executable access and permissions."
        ) from None
    try:
        try:
            stdout, _ = process.communicate(timeout=remaining(deadline))
        except subprocess.TimeoutExpired:
            raise RuntimeFailure(
                f"{stage} timed out; retry the plugin status command with --repair."
            ) from None
        if process.returncode:
            raise RuntimeFailure(
                f"{stage} failed (exit code {process.returncode}); "
                "retry the plugin status command with --repair."
            )
        return stdout
    finally:
        # Children can survive the group leader, including failed build backends.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def package_version(root: Path) -> str:
    # Also works with the repository's Python 3.10 test runner.
    text = (root / "pyproject.toml").read_text()
    match = re.search(r'^version = "([^"]+)"', text, re.M)
    if not match:
        raise RuntimeFailure("Missing package version.")
    return match.group(1)


def interpreter_record(
    root: Path, directory: Path, deadline: float, *, verify_imports: bool = True
) -> dict:
    interpreter = directory / "venv/bin/python"
    script = (
        "import importlib.metadata,json,sys; "
        "import memflow,mcp,qdrant_client,httpx,yaml; "
        "from memflow.plugin_sparse import get_model; get_model(); "
        "print(json.dumps({'python_version':sys.version.split()[0],"
        "'prefix':sys.prefix,'version':importlib.metadata.version('memflow')}))"
    )
    try:
        if verify_imports:
            value = json.loads(
                run_child(
                    [str(interpreter), "-I", "-c", script],
                    deadline=deadline,
                    stage="Runtime import validation",
                )
            )
        else:
            # Ordinary hooks already run this check with the published venv's
            # interpreter. Import validation belongs to publication/diagnosis.
            value = {
                "python_version": sys.version.split()[0],
                "prefix": sys.prefix,
                "version": importlib.metadata.version("memflow"),
            }
        if (
            value["version"] != package_version(root)
            or not value["python_version"].startswith(PYTHON_SELECTOR + ".")
            or Path(value["prefix"]).resolve() != directory / "venv"
        ):
            raise ValueError
        return {
            "python_version": value["python_version"],
            "interpreter": str(interpreter),
        }
    except (
        OSError,
        ValueError,
        KeyError,
        importlib.metadata.PackageNotFoundError,
    ):
        raise RuntimeFailure("Runtime interpreter or imports are invalid.") from None


def check_ready(
    root: Path,
    directory: Path,
    identity: str,
    deadline: float,
    *,
    verify_imports: bool = True,
) -> dict:
    record = read_state(directory)
    if record.get("runtime_id") != identity or record.get("platform") != platform_tag():
        raise RuntimeFailure("Runtime lifecycle is unknown. " + RECOVERY)
    if record["state"] != "published":
        raise RuntimeFailure(
            "Runtime is incomplete; run the plugin status command with --repair."
        )
    try:
        actual = interpreter_record(
            root, directory, deadline, verify_imports=verify_imports
        )
        if any(record.get(key) != value for key, value in actual.items()):
            raise ValueError
    except RuntimeFailure as exc:
        raise RuntimeFailure(
            f"Published runtime is damaged. {exc} {RECOVERY}"
        ) from None
    except ValueError:
        raise RuntimeFailure("Published runtime is damaged. " + RECOVERY) from None
    return record


def controlled_uv_environment(data: Path, directory: Path) -> dict[str, str]:
    # The launcher validates and translates the saved plugin option for uv.
    system_certs = os.environ.get("UV_SYSTEM_CERTS", "false")
    if system_certs not in {"true", "false"}:
        raise RuntimeFailure("The installation certificate option must be boolean.")
    return {
        "HOME": os.environ.get("HOME", str(data)),
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "UV_CACHE_DIR": str(data / "uv-cache"),
        "UV_PYTHON_INSTALL_DIR": str(data / "python"),
        "UV_PROJECT_ENVIRONMENT": str(directory / "venv"),
        "UV_NO_ENV_FILE": "1",
        "UV_NO_CONFIG": "1",
        "UV_SYSTEM_CERTS": system_certs,
        "PYTHONNOUSERSITE": "1",
    }


def ensure(root: Path, data: Path, uv: str, deadline: float) -> None:
    identity = read_identity(root)
    tag = platform_tag()
    parent = data / "runtimes" / identity
    directory = parent / tag
    parent.mkdir(parents=True, exist_ok=True)
    with (parent / f".{tag}.lock").open("a") as lock:
        while True:
            remaining(deadline)
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(min(0.1, remaining(deadline)))
        baseline = {"schema": 1, "runtime_id": identity, "platform": tag}
        if directory.exists():
            state = read_state(directory)
            if any(state.get(k) != v for k, v in baseline.items()):
                raise RuntimeFailure("Runtime lifecycle is unknown. " + RECOVERY)
            if state["state"] == "published":
                check_ready(root, directory, identity, deadline)
                return
        else:
            directory.mkdir()
            atomic_json(directory / "state.json", {**baseline, "state": "incomplete"})
        # Build backends may write in their source directory. The installed wheel
        # is built from a disposable source copy, never Claude's plugin cache.
        with tempfile.TemporaryDirectory(prefix="build-", dir=data) as staging:
            source = Path(staging)
            shutil.copytree(
                root / "memflow",
                source / "memflow",
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            for name in ("pyproject.toml", "uv.lock", "README.md", "LICENSE"):
                shutil.copy2(root / name, source / name)
            env = controlled_uv_environment(data, directory)
            command = [
                uv,
                "sync",
                "--locked",
                "--no-dev",
                "--no-default-groups",
                "--no-editable",
                "--no-config",
                "--managed-python",
                "--python",
                sys.executable,
                "--project",
                str(source),
            ]
            for extra in EXTRAS:
                command.extend(["--extra", extra])
            run_child(
                command, deadline=deadline, env=env, stage="Dependency installation"
            )
        run_child(
            [str(directory / "venv/bin/python"), "-I", "-m", "memflow.plugin_sparse"],
            deadline=deadline,
            env=env,
            stage="BM25 resource preparation",
        )
        actual = interpreter_record(root, directory, deadline)
        atomic_json(
            directory / "state.json", {**baseline, **actual, "state": "published"}
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=("ensure", "check", "check-published", "identity", "check-identity"),
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--uv")
    parser.add_argument("--deadline", type=float)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.mode in {"identity", "check-identity"}:
        identity = runtime_id(root)
        if args.mode == "identity":
            print(identity)
            return 0
        return 0 if identity == read_identity(root) else 1
    if args.data is None:
        parser.error("--data is required")
    deadline = args.deadline or time.time() + 10

    def cancelled(signum, frame):
        raise RuntimeFailure(
            "Runtime preparation cancelled; retry the plugin status command with --repair."
        )

    signal.signal(signal.SIGTERM, cancelled)
    signal.signal(signal.SIGINT, cancelled)
    try:
        data = args.data.resolve()
        if args.mode in {"check", "check-published"}:
            identity = read_identity(root)
            directory = data / "runtimes" / identity / platform_tag()
            check_ready(
                root, directory, identity, deadline, verify_imports=args.mode == "check"
            )
        else:
            if not args.uv:
                parser.error("--uv is required")
            ensure(root, data, args.uv, deadline)
        return 0
    except RuntimeFailure as exc:
        print(str(exc), file=sys.stderr)
    except OSError as exc:
        print(
            f"Runtime filesystem operation failed (OS error {exc.errno}); "
            "check plugin data access and permissions.",
            file=sys.stderr,
        )
    except Exception as exc:
        print(
            f"Runtime preparation failed ({type(exc).__name__}); "
            "inspect the plugin status command.",
            file=sys.stderr,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
