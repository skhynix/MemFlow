# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""The installer manages SkillRet and SkillFeed; SkillReason has its own downloader."""

import pytest

from benchmark import install_benchmark


@pytest.mark.parametrize("command", ["skill_ret_bench", "all"])
def test_installer_forwards_skillret_options(monkeypatch, command):
    calls = []
    monkeypatch.setattr(
        "sys.argv",
        ["install_benchmark", command, "--force", "--commit-hash-skillret", "abc123"],
    )
    monkeypatch.setattr(
        install_benchmark,
        "install_skill_ret_bench",
        lambda **kwargs: calls.append(kwargs),
    )
    # "all" now installs SkillFeed too; stub it so the test stays offline.
    monkeypatch.setattr(
        install_benchmark,
        "install_skill_feed_bench",
        lambda **kwargs: calls.append(("skill_feed", kwargs)),
    )
    assert install_benchmark.main() == 0
    assert calls[0] == {"force": True, "commit_hash": "abc123"}
    if command == "all":
        assert ("skill_feed", {"force": True}) in calls
    else:
        assert len(calls) == 1


@pytest.mark.parametrize(
    "args",
    [
        ["proced_mem_bench"],
        ["wikihow_procedure_silver"],
        ["skill_reason_bench"],
        ["all", "--raw-dir", "/tmp/raw"],
        ["all", "--commit-hash-procmem", "abc123"],
    ],
)
def test_unsupported_installer_input_has_no_side_effects(monkeypatch, args):
    def forbidden(*args, **kwargs):
        raise AssertionError("invalid arguments must not install data")

    monkeypatch.setattr("sys.argv", ["install_benchmark", *args])
    monkeypatch.setattr(install_benchmark, "install_skill_ret_bench", forbidden)
    with pytest.raises(SystemExit) as exc:
        install_benchmark.main()
    assert exc.value.code == 2


def test_missing_only_installer_reuses_complete_checkout(tmp_path, monkeypatch):
    base = tmp_path / install_benchmark.SKILL_RET_BENCH_PATH
    for name in (
        install_benchmark.SKILL_RET_CORPUS_JSONL,
        install_benchmark.SKILL_RET_QUERIES_JSONL,
    ):
        path = base / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n")
    monkeypatch.setattr(
        install_benchmark,
        "run_cmd",
        lambda *a, **kw: pytest.fail("prepared files must not update Git"),
    )
    install_benchmark.install_skill_ret_bench(project_root=tmp_path, missing_only=True)


def test_missing_only_installer_restores_only_missing_file(tmp_path, monkeypatch):
    base = tmp_path / install_benchmark.SKILL_RET_BENCH_PATH
    corpus = base / install_benchmark.SKILL_RET_CORPUS_JSONL
    corpus.parent.mkdir(parents=True)
    corpus.write_text("existing corpus\n")
    calls = []

    def run(cmd, cwd=None):
        calls.append(cmd)
        if cmd[:3] == ["git", "checkout", "HEAD"]:
            queries = base / install_benchmark.SKILL_RET_QUERIES_JSONL
            queries.parent.mkdir(parents=True)
            queries.write_text("{}\n")

    monkeypatch.setattr(install_benchmark, "run_cmd", run)
    install_benchmark.install_skill_ret_bench(project_root=tmp_path, missing_only=True)
    assert calls == [
        ["git", "checkout", "HEAD", "--", install_benchmark.SKILL_RET_QUERIES_JSONL],
        ["git", "lfs", "pull", "--include", install_benchmark.SKILL_RET_QUERIES_JSONL],
    ]
    assert corpus.read_text() == "existing corpus\n"
