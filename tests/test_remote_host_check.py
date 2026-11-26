# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/check-remote-host.py"
spec = importlib.util.spec_from_file_location("remote_host_check", SCRIPT)
host = importlib.util.module_from_spec(spec)
spec.loader.exec_module(host)


@pytest.mark.parametrize(
    "suffix",
    [
        "",
        "\n<system-reminder>Host annotation</system-reminder>",
        "\n<system-reminder>First</system-reminder>\n"
        "<system-reminder>Second</system-reminder>\n",
    ],
)
def test_host_annotations_preserve_json_values(suffix):
    payload = {
        "configuration": "valid",
        "note": 'Literal <system-reminder> text, quotes " and Unicode 한글',
    }
    value = " \n" + json.dumps(payload) + suffix
    assert list(host.decode_objects(value)) == [payload]
    wrapper = {"type": "tool_result", "content": value}
    assert list(host.decode_objects([wrapper])) == [wrapper, payload]


@pytest.mark.parametrize(
    "suffix",
    [
        "unknown host text",
        '{"configuration":"invalid"}',
        "<system-reminder>unclosed",
        "<system-reminder>note</system-reminder>unexpected tail",
        "<system-reminder><system-reminder>nested</system-reminder>",
        "<system-reminder>one</system-reminder>gap"
        "<system-reminder>two</system-reminder>",
    ],
)
def test_unrecognized_or_incomplete_annotations_do_not_make_results_valid(suffix):
    assert list(host.decode_objects('{"configuration":"valid"}\n' + suffix)) == []


@pytest.mark.parametrize("system_certs", [False, True])
def test_certificate_option_reaches_both_plugin_installations(
    tmp_path, monkeypatch, system_certs
):
    source = tmp_path / "source"
    tracked = [".claude-plugin/marketplace.json", "plugins/memflow-local/mcp.json"]
    for name in tracked:
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((SCRIPT.parents[1] / name).read_bytes())
    root = tmp_path / "fixture"
    root.mkdir()
    monkeypatch.setattr(host, "REPO", source)
    monkeypatch.setattr(host, "ROOT", root)
    monkeypatch.setattr(
        host.subprocess, "check_output", lambda *args, **kwargs: "\0".join(tracked)
    )
    commands = []

    class InstallationsCaptured(Exception):
        pass

    def run(command, **kwargs):
        if command[:2] == ["claude", "plugin"]:
            commands.append(command)
            if len(commands) == 3:
                raise InstallationsCaptured
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(host.subprocess, "run", run)
    with pytest.raises(InstallationsCaptured):
        host.check_marketplace_installation(12345, system_certs=system_certs)
    assert "install_system_certs=true" not in commands[0]
    assert [command[3] for command in commands[1:]] == [
        "memflow@memflow-plugins",
        "memflow-local@memflow-plugins",
    ]
    for command in commands[1:]:
        assert ("install_system_certs=true" in command) == system_certs
        if system_certs:
            assert command[command.index("install_system_certs=true") - 1] == "--config"


@pytest.fixture
def verification_data(tmp_path, monkeypatch):
    monkeypatch.setattr(host, "ROOT", tmp_path)
    monkeypatch.setattr(
        host.subprocess, "check_output", lambda *args, **kwargs: "fixture Claude\n"
    )
    for case, name, skills in (
        ("success", "memflow", ["catalog", "list", "status"]),
        ("local", "memflow-local", ["add", "catalog", "list", "status", "sync"]),
    ):
        run = tmp_path / "runs" / case
        run.mkdir(parents=True)
        initialization = {
            "subtype": "init",
            "slash_commands": [f"{name}:{skill}" for skill in skills],
            "plugins": [{"name": name}],
        }
        (run / "stdout.jsonl").write_text(json.dumps(initialization) + "\n")
        data = tmp_path / "config/plugins/data" / (name + "-memflow-plugins")
        state = data / "runtimes/runtime/platform/state.json"
        state.parent.mkdir(parents=True)
        state.write_text('{"state":"published"}')
    requests, restores = [], []
    for case in (
        "success",
        "warm",
        "download_error",
        "corrupt_bundle",
        "download_timeout",
        "hook_timeout",
        "search_error",
        "helper_unavailable",
    ):
        ready = case in {"success", "warm", "search_error"}
        first = "" if case == "search_error" else "PROBE_CATALOG_OK"
        last = (
            "PROBE_SKILL_BODY PROBE_REFERENCE_OK PROBE_SCRIPT_OK"
            if ready
            else "requires_local_restore"
            if case == "hook_timeout"
            else "local_restore_failed"
        )
        requests.extend(
            {"case": case, "messages": [{"content": text}], "time": 2}
            for text in (first, last)
        )
        if ready:
            run = tmp_path / "runs" / case
            run.mkdir(parents=True, exist_ok=True)
            (run / "successful-reads.json").write_text('{"skill_id":"probe"}')
            restores.append(
                {
                    "case": case,
                    "root": str(tmp_path / "removed" / case),
                    "binary_exact": True,
                    "hidden_file": True,
                    "empty_directory": True,
                    "executable": True,
                }
            )
    requests.append({"case": "resume", "messages": [{"content": "expired"}]})
    records = {
        "model-requests.jsonl": requests,
        "restores.jsonl": restores,
        "resume-downloads.jsonl": [{"before": 1, "after": 1}],
        "hook-results.jsonl": [{"case": "success", "event": "SessionStart", "time": 1}],
    }
    monkeypatch.setattr(host, "records", lambda name: records.get(name, []))
    (tmp_path / "debug-verification.json").write_text("[]")
    return records


@pytest.mark.parametrize("builtins", [False, True])
def test_host_verification_accepts_builtin_plugins_and_records_policy(
    verification_data, tmp_path, builtins, capsys
):
    if builtins:
        for case in ("success", "local"):
            path = tmp_path / "runs" / case / "stdout.jsonl"
            initialization = json.loads(path.read_text())
            initialization["plugins"].extend(
                {"name": f"host-{i}", "source": f"host-{i}@builtin"} for i in range(3)
            )
            path.write_text(json.dumps(initialization) + "\n")
    host.verify(system_certs=builtins)
    report = json.loads((tmp_path / "verification.json").read_text())
    assert report["install_system_certs"] == builtins
    assert len(report["cases"]) == 8
    assert "All host checks passed" in capsys.readouterr().out


def test_host_verification_rejects_unexpected_installed_plugins(
    verification_data, tmp_path
):
    path = tmp_path / "runs/success/stdout.jsonl"
    initialization = json.loads(path.read_text())
    initialization["plugins"].append({"name": "unexpected", "source": "other@market"})
    path.write_text(json.dumps(initialization) + "\n")
    with pytest.raises(AssertionError):
        host.verify()
    assert not (tmp_path / "verification.json").exists()


@pytest.mark.parametrize("case", ["success", "warm", "search_error"])
@pytest.mark.parametrize("status", ["local_restore_failed", "requires_local_restore"])
@pytest.mark.parametrize("text_blocks", [False, True])
def test_degraded_restoration_cannot_pass_success_cases(
    verification_data, tmp_path, case, status, text_blocks, capsys
):
    messages = [
        row for row in verification_data["model-requests.jsonl"] if row["case"] == case
    ]
    result = json.dumps({"status": status}) + (
        "\n<system-reminder>Host annotation</system-reminder>"
    )
    messages[-1]["messages"].append(
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_probe_skill",
                    "content": [{"type": "text", "text": result}]
                    if text_blocks
                    else result,
                }
            ],
        }
    )
    with pytest.raises(AssertionError, match=case):
        host.verify()
    assert not (tmp_path / "verification.json").exists()
    assert "All host checks passed" not in capsys.readouterr().out


def test_quoted_failure_status_in_skill_content_is_not_a_failed_result(
    verification_data, tmp_path
):
    messages = [
        row
        for row in verification_data["model-requests.jsonl"]
        if row["case"] == "success"
    ]
    messages[-1]["messages"].append(
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_probe_skill",
                    "content": json.dumps(
                        {"content": '{"status":"local_restore_failed"}'}
                    ),
                }
            ],
        }
    )
    host.verify()
    assert (tmp_path / "verification.json").exists()
