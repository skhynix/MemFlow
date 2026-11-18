# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Runtime publication, concurrency, and recovery use isolated plugin data."""

import concurrent.futures
import fcntl
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "plugin_bootstrap", ROOT / "scripts/plugin-bootstrap.py"
)
bootstrap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bootstrap)


@pytest.fixture
def layout(tmp_path):
    root = tmp_path / "plugin 'quotes' $() ; cache"
    root.mkdir()
    (root / "memflow").mkdir()
    (root / "scripts").mkdir()
    (root / "memflow/__init__.py").write_text("# source\n")
    for name in ("pyproject.toml", "uv.lock", "README.md", "LICENSE"):
        shutil.copy2(ROOT / name, root / name)
    for name in ("plugin-bootstrap.py", "plugin-runtime.sh"):
        shutil.copy2(ROOT / "scripts" / name, root / "scripts" / name)
    identity = bootstrap.runtime_id(root)
    (root / "plugin-runtime-id.txt").write_text(identity + "\n")
    data = tmp_path / "data 'quotes' $() ;"
    data.mkdir()
    directory = data / "runtimes" / identity / bootstrap.platform_tag()
    return root, data, directory


@pytest.fixture
def installer(monkeypatch, layout):
    root, data, directory = layout
    actual = {
        "python_version": "3.12.15",
        "interpreter": str(directory / "venv/bin/python"),
    }
    run = Mock(return_value="")
    monkeypatch.setattr(bootstrap, "run_child", run)
    monkeypatch.setattr(bootstrap, "interpreter_record", lambda *args, **kwargs: actual)
    return run


@pytest.fixture
def published_runtime(layout, monkeypatch):
    root, _, directory = layout
    record = {
        "schema": 1,
        "state": "published",
        "runtime_id": bootstrap.read_identity(root),
        "platform": bootstrap.platform_tag(),
        "python_version": "3.12.15",
        "interpreter": str(directory / "venv/bin/python"),
    }
    directory.mkdir(parents=True)
    bootstrap.atomic_json(directory / "state.json", record)
    monkeypatch.setattr(bootstrap.sys, "version", "3.12.15")
    monkeypatch.setattr(bootstrap.sys, "prefix", str(directory / "venv"))
    monkeypatch.setattr(
        bootstrap.importlib.metadata,
        "version",
        lambda name: bootstrap.package_version(root),
    )
    return record


def test_published_check_avoids_import_probe(layout, published_runtime, monkeypatch):
    root, _, directory = layout
    probe = Mock(side_effect=AssertionError("dependency imports on ordinary hook"))
    monkeypatch.setattr(bootstrap, "run_child", probe)
    assert (
        bootstrap.check_ready(
            root,
            directory,
            bootstrap.read_identity(root),
            time.time() + 5,
            verify_imports=False,
        )
        == published_runtime
    )
    probe.assert_not_called()
    # Explicit diagnosis must still test whether dependencies can be imported.
    probe.side_effect = bootstrap.RuntimeFailure("broken dependency")
    with pytest.raises(bootstrap.RuntimeFailure, match="Published runtime is damaged"):
        bootstrap.check_ready(
            root, directory, bootstrap.read_identity(root), time.time() + 5
        )
    probe.assert_called_once()


@pytest.mark.parametrize(
    "key,value",
    [
        ("state", "incomplete"),
        ("runtime_id", "0" * 64),
        ("platform", "different"),
        ("python_version", "3.12.1"),
        ("interpreter", "/different/venv/bin/python"),
    ],
)
def test_published_check_rejects_changed_publication(
    layout, published_runtime, key, value
):
    root, _, directory = layout
    published_runtime[key] = value
    bootstrap.atomic_json(directory / "state.json", published_runtime)
    with pytest.raises(bootstrap.RuntimeFailure):
        bootstrap.check_ready(
            root,
            directory,
            bootstrap.read_identity(root),
            time.time() + 5,
            verify_imports=False,
        )


@pytest.mark.parametrize("damage", ["python", "prefix", "version", "missing_package"])
def test_published_check_rejects_wrong_interpreter_or_package(
    layout, published_runtime, monkeypatch, damage
):
    root, _, directory = layout
    if damage == "python":
        monkeypatch.setattr(bootstrap.sys, "version", "3.11.15")
    elif damage == "prefix":
        monkeypatch.setattr(bootstrap.sys, "prefix", "/different/venv")
    else:
        version = Mock(return_value="9.9.9")
        if damage == "missing_package":
            version.side_effect = bootstrap.importlib.metadata.PackageNotFoundError
        monkeypatch.setattr(bootstrap.importlib.metadata, "version", version)
    with pytest.raises(bootstrap.RuntimeFailure, match="Published runtime is damaged"):
        bootstrap.check_ready(
            root,
            directory,
            bootstrap.read_identity(root),
            time.time() + 5,
            verify_imports=False,
        )


@pytest.mark.parametrize(
    "mode,event,check",
    [
        ("hook", None, "check-published"),
        ("hook", "startup", "check"),
        ("mcp", None, "check"),
        ("diagnose", None, "check"),
        ("ensure", None, "check"),
    ],
)
def test_launcher_limits_import_checks_to_startup_and_diagnostics(
    layout, tmp_path, mode, event, check
):
    root, data, directory = layout
    python = directory / "venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$MEMFLOW_TEST_INVOCATIONS"\n')
    python.chmod(0o755)
    calls = tmp_path / "interpreter-calls"
    result = subprocess.run(
        [
            "sh",
            str(root / "scripts/plugin-runtime.sh"),
            mode,
            "--profile",
            "local",
            "--root",
            str(root),
            "--data",
            str(data),
            *(["--event", event] if event else []),
        ],
        env={"PATH": os.environ["PATH"], "MEMFLOW_TEST_INVOCATIONS": str(calls)},
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 0
    assert calls.read_text().splitlines()[0] == (
        f"-I {root}/scripts/plugin-bootstrap.py {check} --root {root} --data {data}"
    )


@pytest.mark.parametrize(
    ("system", "machine", "expected"),
    [
        ("Linux", "x86_64", "linux-x86_64"),
        ("Linux", "aarch64", "linux-arm64"),
        ("Darwin", "arm64", "darwin-arm64"),
    ],
)
def test_supported_runtime_platforms(monkeypatch, system, machine, expected):
    monkeypatch.setattr(bootstrap.platform, "system", lambda: system)
    monkeypatch.setattr(bootstrap.platform, "machine", lambda: machine)
    assert bootstrap.platform_tag() == expected


def test_bootstrap_rejects_intel_macos_before_preparation(layout, monkeypatch):
    root, data, _ = layout
    monkeypatch.setattr(bootstrap.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(bootstrap.platform, "machine", lambda: "x86_64")
    with pytest.raises(bootstrap.RuntimeFailure, match="Intel macOS is not supported"):
        bootstrap.ensure(root, data, "/nonexistent/uv", time.time() + 5)
    assert list(data.iterdir()) == []


@pytest.mark.parametrize(
    ("mode", "event", "exit_code"),
    [
        ("diagnose", None, 2),
        ("ensure", None, 2),
        ("mcp", None, 2),
        ("hook", None, 0),
        ("hook", "startup", 0),
    ],
)
def test_launcher_skips_intel_macos_without_blocking_hooks(
    layout, tmp_path, mode, event, exit_code
):
    root, data, _ = layout
    binaries = tmp_path / "bin"
    binaries.mkdir()
    uname = binaries / "uname"
    uname.write_text(
        '#!/bin/sh\ncase "$1" in -s) echo Darwin ;; -m) echo x86_64 ;; esac\n'
    )
    uname.chmod(0o755)
    (binaries / "cat").symlink_to(shutil.which("cat"))
    result = subprocess.run(
        [
            "/bin/sh",
            str(root / "scripts/plugin-runtime.sh"),
            mode,
            "--profile",
            "local",
            "--root",
            str(root),
            "--data",
            str(data),
            *(["--event", event] if event else []),
        ],
        env={"PATH": str(binaries)},
        text=True,
        capture_output=True,
        timeout=5,
    )
    assert result.returncode == exit_code
    assert result.stdout == ""
    assert "Intel macOS is not supported" in result.stderr
    assert list(data.iterdir()) == []


def test_identity_excludes_mutable_files_but_includes_packaged_inputs(layout):
    root, _, _ = layout
    original = bootstrap.runtime_id(root)
    (root / "plugin-runtime-id.txt").write_text("mutable\n")
    (root / "unrelated.tmp").write_text("ignored")
    (root / "README.md").write_text("documentation")
    assert bootstrap.runtime_id(root) == original
    (root / "memflow/new.py").write_text("pass\n")
    assert bootstrap.runtime_id(root) != original


def test_publish_uses_final_environment_and_staged_source(layout, installer):
    root, data, directory = layout
    bootstrap.ensure(root, data, "/path/uv", time.time() + 5)
    state = json.loads((directory / "state.json").read_text())
    assert state["state"] == "published"
    installation, preparation = installer.call_args_list
    command = installation.args[0]
    assert command[command.index("--extra") + 1] == "hybrid"
    assert preparation.args[0][-2:] == ["-m", "memflow.plugin_sparse"]
    assert preparation.kwargs["env"] == installation.kwargs["env"]
    assert "--locked" in command and "--no-editable" in command
    assert "--no-default-groups" in command
    assert command[command.index("--project") + 1].startswith(str(data / "build-"))
    env = installer.call_args.kwargs["env"]
    assert env["UV_PROJECT_ENVIRONMENT"] == str(directory / "venv")
    assert not (root / ".venv").exists()
    bootstrap.ensure(root, data, "/path/uv", time.time() + 5)
    assert installer.call_count == 2


@pytest.mark.parametrize("stage", ["dependencies", "bm25"])
def test_failed_setup_can_retry_only_known_incomplete_state(layout, installer, stage):
    root, data, directory = layout
    failure = bootstrap.RuntimeFailure("install failed")
    installer.side_effect = failure if stage == "dependencies" else ["", failure]
    with pytest.raises(bootstrap.RuntimeFailure):
        bootstrap.ensure(root, data, "/path/uv", time.time() + 5)
    assert json.loads((directory / "state.json").read_text())["state"] == "incomplete"
    installer.side_effect = None
    bootstrap.ensure(root, data, "/path/uv", time.time() + 5)
    assert json.loads((directory / "state.json").read_text())["state"] == "published"


@pytest.mark.parametrize(
    "state",
    [
        None,
        "{",
        "[]",
        '{"schema":2,"state":"incomplete"}',
        '{"schema":1,"state":"broken"}',
    ],
)
def test_unknown_runtime_refuses_installation(layout, installer, state):
    root, data, directory = layout
    directory.mkdir(parents=True)
    if state is not None:
        (directory / "state.json").write_text(state)
    with pytest.raises(bootstrap.RuntimeFailure, match="unknown"):
        bootstrap.ensure(root, data, "/path/uv", time.time() + 5)
    installer.assert_not_called()


def test_published_damage_never_synchronizes_in_place(layout, installer, monkeypatch):
    root, data, directory = layout
    bootstrap.ensure(root, data, "/path/uv", time.time() + 5)
    monkeypatch.setattr(
        bootstrap,
        "interpreter_record",
        Mock(side_effect=bootstrap.RuntimeFailure("damaged")),
    )
    with pytest.raises(bootstrap.RuntimeFailure, match="Published runtime is damaged"):
        bootstrap.ensure(root, data, "/path/uv", time.time() + 5)
    assert installer.call_count == 2
    assert json.loads((directory / "state.json").read_text())["state"] == "published"


def test_simultaneous_sessions_install_once(layout, installer):
    root, data, _ = layout
    installer.side_effect = lambda *args, **kwargs: time.sleep(0.1)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(bootstrap.ensure, root, data, "/path/uv", time.time() + 5)
            for _ in range(2)
        ]
        for future in futures:
            future.result(timeout=5)
    assert installer.call_count == 2


def test_lock_wait_consumes_overall_deadline(layout, installer):
    root, data, directory = layout
    directory.parent.mkdir(parents=True)
    with (directory.parent / f".{bootstrap.platform_tag()}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(bootstrap.RuntimeFailure, match="timed out"):
            bootstrap.ensure(root, data, "/path/uv", time.time() + 0.1)
    installer.assert_not_called()


def test_new_runtime_identity_does_not_mutate_old_publication(layout, installer):
    root, data, directory = layout
    bootstrap.ensure(root, data, "/path/uv", time.time() + 5)
    original = (directory / "state.json").read_bytes()
    (root / "memflow/new.py").write_text("pass\n")
    new_id = bootstrap.runtime_id(root)
    (root / "plugin-runtime-id.txt").write_text(new_id)
    bootstrap.ensure(root, data, "/path/uv", time.time() + 5)
    assert (directory / "state.json").read_bytes() == original
    assert (
        data / "runtimes" / new_id / bootstrap.platform_tag() / "state.json"
    ).exists()
    assert installer.call_count == 4


def test_timeout_terminates_provisioning_child(tmp_path):
    pid = tmp_path / "pid"
    command = [
        sys.executable,
        "-c",
        "import os,time,pathlib,sys; pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(30)",
        str(pid),
    ]
    with pytest.raises(bootstrap.RuntimeFailure, match="timed out"):
        bootstrap.run_child(command, deadline=time.time() + 0.3)
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid.read_text()), 0)


def test_failed_install_reports_stage_and_exit_without_child_output(layout, tmp_path):
    root, data, directory = layout
    uv = tmp_path / "failing-uv"
    uv.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "print('https://private-token@build-server')\n"
        "print('https://private-token@build-server', file=sys.stderr)\n"
        "sys.exit(7)\n"
    )
    uv.chmod(0o755)
    result = subprocess.run(
        [
            sys.executable,
            str(root / "scripts/plugin-bootstrap.py"),
            "ensure",
            "--root",
            str(root),
            "--data",
            str(data),
            "--uv",
            str(uv),
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 1
    assert result.stdout == ""
    assert "Dependency installation failed (exit code 7)" in result.stderr
    assert "private-token" not in result.stderr
    assert bootstrap.read_state(directory)["state"] == "incomplete"


def test_missing_child_reports_stage_and_errno_without_path(tmp_path):
    with pytest.raises(bootstrap.RuntimeFailure) as caught:
        bootstrap.run_child(
            [str(tmp_path / "private-executable")],
            deadline=time.time() + 5,
            stage="Dependency installation",
        )
    assert "Dependency installation could not start (OS error 2)" in str(caught.value)
    assert "private-executable" not in str(caught.value)


def test_published_import_failure_retains_diagnostic(layout, published_runtime):
    root, _, directory = layout
    interpreter = directory / "venv/bin/python"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text("#!/bin/sh\nexit 9\n")
    interpreter.chmod(0o755)
    with pytest.raises(bootstrap.RuntimeFailure) as caught:
        bootstrap.check_ready(
            root, directory, bootstrap.read_identity(root), time.time() + 5
        )
    assert "Published runtime is damaged" in str(caught.value)
    assert "Runtime import validation failed (exit code 9)" in str(caught.value)


@pytest.mark.parametrize("mode", ["startup", "mcp"])
def test_preparation_output_stays_off_hook_and_mcp_stdout(
    layout, tmp_path, monkeypatch, mode
):
    root, data, _ = layout
    binaries = tmp_path / "bin"
    binaries.mkdir()
    uv = binaries / "uv"
    uv.write_text(
        "#!/bin/sh\n"
        "if [ \"$1\" = --version ]; then echo 'uv 0.12.24'; exit 0; fi\n"
        "echo 'preparation output'\n"
        "sleep 0.1\n"
        "exit 7\n"
    )
    uv.chmod(0o755)
    monkeypatch.setenv("PATH", str(binaries) + os.pathsep + os.environ["PATH"])
    arguments = (
        ["hook", "--event", "startup"] if mode == "startup" else ["mcp", "--prepare"]
    )
    result = subprocess.run(
        [
            "sh",
            str(root / "scripts/plugin-runtime.sh"),
            *arguments,
            "--profile",
            "local",
            "--root",
            str(root),
            "--data",
            str(data),
        ],
        text=True,
        capture_output=True,
        timeout=5,
    )
    assert result.returncode == (0 if mode == "startup" else 7)
    assert result.stdout == ""
    assert "preparation output" in result.stderr


def test_launcher_diagnostics_and_mcp_do_not_prepare_a_cold_runtime(layout):
    root, data, _ = layout
    for mode in ("diagnose", "mcp"):
        result = subprocess.run(
            [
                "sh",
                str(root / "scripts/plugin-runtime.sh"),
                mode,
                "--profile",
                "local",
                "--root",
                str(root),
                "--data",
                str(data),
            ],
            text=True,
            capture_output=True,
            timeout=5,
        )
        if mode == "mcp":
            assert result.returncode != 0
            assert result.stdout == ""
        else:
            assert "Runtime unavailable" in result.stdout
        assert list(data.iterdir()) == []


def test_bootstrap_environment_does_not_include_secrets_or_uv_overrides(
    layout, monkeypatch
):
    _, data, directory = layout
    monkeypatch.setenv("UV_INDEX_URL", "https://secret@index")
    monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_QDRANT_API_KEY", "secret")
    env = bootstrap.controlled_uv_environment(data, directory)
    assert "secret" not in str(env)
    assert env["UV_NO_ENV_FILE"] == "1"


@pytest.fixture
def uv_capture(layout, monkeypatch, tmp_path):
    for name in (
        "CLAUDE_PLUGIN_OPTION_INSTALL_SYSTEM_CERTS",
        "MEMFLOW_PLUGIN_INSTALL_SYSTEM_CERTS",
        "UV_SYSTEM_CERTS",
        "UV_NATIVE_TLS",
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in {
        "UV_SYSTEM_CERTS": "true",
        "UV_NATIVE_TLS": "true",
        "UV_INDEX_URL": "https://secret@index",
        "UV_INSECURE_HOST": "*",
        "HTTPS_PROXY": "https://secret@proxy",
        "SSL_CERT_FILE": "/private/cert.pem",
        "CLAUDE_PLUGIN_OPTION_QDRANT_API_KEY": "secret",
    }.items():
        monkeypatch.setenv(name, value)
    binaries = tmp_path / "bin"
    binaries.mkdir()
    captured = tmp_path / "uv-environment.json"
    uv = binaries / "uv"
    uv.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "if sys.argv[1:] == ['--version']:\n"
        "    print('uv 0.12.24')\n"
        "else:\n"
        f"    pathlib.Path({str(captured)!r}).write_text(json.dumps(dict(os.environ)))\n"
        "    print('installer output')\n"
        "    sys.exit(1)\n"
    )
    uv.chmod(0o755)
    monkeypatch.setenv("PATH", str(binaries) + os.pathsep + os.environ["PATH"])
    return uv, captured


@pytest.mark.parametrize(
    "mode,option,arguments,expected",
    [
        ("ensure", None, [], "false"),
        ("startup", "true", [], "true"),
        ("startup", "false", [], "false"),
        ("mcp", None, [], "false"),
        ("mcp", "true", [], "true"),
        ("mcp", "false", [], "false"),
        ("ensure", None, ["--system-certs", "true"], "true"),
        ("ensure", None, ["--system-certs", "false"], "false"),
        ("ensure", "true", ["--system-certs", "false"], "false"),
        ("ensure", "false", ["--system-certs", "true"], "true"),
    ],
)
def test_saved_certificate_choice_controls_both_install_stages(
    layout,
    installer,
    monkeypatch,
    tmp_path,
    uv_capture,
    mode,
    option,
    arguments,
    expected,
):
    root, data, _ = layout
    uv, captured = uv_capture
    if option is not None:
        variable = (
            "MEMFLOW_PLUGIN_INSTALL_SYSTEM_CERTS"
            if mode == "mcp"
            else "CLAUDE_PLUGIN_OPTION_INSTALL_SYSTEM_CERTS"
        )
        monkeypatch.setenv(variable, option)
    command = {
        "startup": ["hook", "--event", "startup"],
        "mcp": ["mcp", "--prepare"],
        "ensure": ["ensure"],
    }[mode]
    # Ambient uv settings must not override either saved choice.
    monkeypatch.setenv("UV_SYSTEM_CERTS", "false" if expected == "true" else "true")
    result = subprocess.run(
        [
            "/bin/sh",
            str(root / "scripts/plugin-runtime.sh"),
            *command,
            "--profile",
            "local",
            "--root",
            str(root),
            "--data",
            str(data),
            *arguments,
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=10,
    )
    # The fake uv stops after capturing Python preparation; startup stays usable.
    assert result.returncode == (0 if mode == "startup" else 1)
    if mode == "mcp":
        assert result.stdout == ""  # Failed preparation cannot pollute MCP stdout.
    first_stage = json.loads(captured.read_text())
    assert first_stage["UV_SYSTEM_CERTS"] == expected
    # Bootstrap receives the launcher's normalized value, not the parent shell's.
    monkeypatch.setenv("UV_SYSTEM_CERTS", first_stage["UV_SYSTEM_CERTS"])
    bootstrap.ensure(root, data, str(uv), time.time() + 5)
    for env in (first_stage, installer.call_args.kwargs["env"]):
        assert env["UV_SYSTEM_CERTS"] == expected
        assert "secret" not in str(env)
        assert (
            not {
                "UV_NATIVE_TLS",
                "UV_INDEX_URL",
                "UV_INSECURE_HOST",
                "HTTPS_PROXY",
                "SSL_CERT_FILE",
                "CLAUDE_PLUGIN_OPTION_INSTALL_SYSTEM_CERTS",
            }
            & env.keys()
        )
        assert env["UV_NO_ENV_FILE"] == env["UV_NO_CONFIG"] == "1"


@pytest.mark.parametrize("mode", ["ensure", "startup", "mcp"])
@pytest.mark.parametrize("value", ["invalid-private-value", "$(touch injected)"])
def test_invalid_certificate_choice_refuses_download_without_evaluation(
    layout, monkeypatch, tmp_path, uv_capture, mode, value
):
    root, data, _ = layout
    _, captured = uv_capture
    if mode == "startup":
        monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_INSTALL_SYSTEM_CERTS", value)
        arguments = ["hook", "--event", "startup"]
    elif mode == "mcp":
        monkeypatch.setenv("MEMFLOW_PLUGIN_INSTALL_SYSTEM_CERTS", value)
        arguments = ["mcp", "--prepare"]
    else:
        arguments = ["ensure", "--system-certs", value]
    result = subprocess.run(
        [
            "/bin/sh",
            str(root / "scripts/plugin-runtime.sh"),
            *arguments,
            "--profile",
            "local",
            "--root",
            str(root),
            "--data",
            str(data),
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=5,
    )
    assert result.returncode == (0 if mode == "startup" else 2)
    assert "must be true or false" in result.stderr
    assert value not in result.stdout + result.stderr
    assert not captured.exists()
    assert not (tmp_path / "injected").exists()
    assert list(data.iterdir()) == []


@pytest.mark.parametrize("value", ["", "invalid", "$(touch injected)"])
def test_bootstrap_refuses_invalid_internal_certificate_choice(
    layout, monkeypatch, value
):
    _, data, directory = layout
    monkeypatch.setenv("UV_SYSTEM_CERTS", value)
    with pytest.raises(bootstrap.RuntimeFailure, match="must be boolean"):
        bootstrap.controlled_uv_environment(data, directory)


def test_remote_unavailable_helper_replaces_pending_without_install(layout):
    root, data, _ = layout
    result = subprocess.run(
        [
            "sh",
            str(root / "scripts/plugin-runtime.sh"),
            "hook",
            "--event",
            "restore",
            "--profile",
            "remote",
            "--root",
            str(root),
            "--data",
            str(data),
        ],
        text=True,
        capture_output=True,
        timeout=5,
    )
    assert result.returncode == 0
    replacement = json.loads(result.stdout)["hookSpecificOutput"][
        "updatedMCPToolOutput"
    ]
    failure = json.loads(replacement[0]["text"])
    assert failure["status"] == "local_restore_failed"
    assert "/memflow:status --repair" in failure["message"]
    assert "skill_root" not in failure
    assert not list(data.glob("runtimes/*"))


@pytest.mark.parametrize("mode", ["hook", "ensure", "diagnose", "mcp", "catalog"])
@pytest.mark.parametrize("profile", [None, "", "invalid", "$(touch injected)"])
def test_launcher_requires_explicit_profile_before_side_effects(layout, mode, profile):
    root, data, _ = layout
    result = subprocess.run(
        [
            "sh",
            str(root / "scripts/plugin-runtime.sh"),
            mode,
            "--root",
            str(root),
            "--data",
            str(data),
            *([] if profile is None else ["--profile", profile]),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 2
    assert "explicit remote or local profile" in result.stderr
    assert result.stdout == ""
    assert not list(data.iterdir())
    assert not (root / "injected").exists()


@pytest.mark.parametrize(
    "profile,module", [("remote", "remote_client"), ("local", "claude_hook")]
)
def test_shared_root_dispatches_hooks_to_selected_profile(
    layout, tmp_path, profile, module
):
    root, _, _ = layout
    data = tmp_path / profile
    python = (
        data
        / "runtimes"
        / bootstrap.read_identity(root)
        / bootstrap.platform_tag()
        / "venv/bin/python"
    )
    python.parent.mkdir(parents=True)
    python.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$MEMFLOW_TEST_INVOCATIONS"\n')
    python.chmod(0o755)
    calls = tmp_path / (profile + "-calls")
    result = subprocess.run(
        [
            "sh",
            str(root / "scripts/plugin-runtime.sh"),
            "hook",
            "--profile",
            profile,
            "--root",
            str(root),
            "--data",
            str(data),
        ],
        env={"PATH": os.environ["PATH"], "MEMFLOW_TEST_INVOCATIONS": str(calls)},
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 0
    assert calls.read_text().splitlines()[-1] == (
        f"-I -m memflow.{module}" + (" hook" if profile == "remote" else "")
    )
