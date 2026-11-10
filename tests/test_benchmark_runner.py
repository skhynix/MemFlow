# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""CLI coverage with real evaluators and adapters, without external services."""

import asyncio
import json
import logging
import os
import random
import sys
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from benchmark import runner


@pytest.fixture
def bench(tmp_path, monkeypatch, clean_env):
    root = tmp_path / "checkout"
    root.mkdir()
    (root / ".env").write_text(
        "MEMFLOW_HYBRID_SEARCH_ENABLED=on\nVECTOR_EMBEDDING_MODEL=dotenv-model\n"
    )
    datasets = {}
    for suite in ("skillret", "skillreason"):
        path = root / f"{suite}.jsonl"
        rows = [
            {
                "query_id": f"q{i}",
                "query": f"request {i}",
                "skill_ids": ["s1"],
                "positive_ids": ["s1"],
                "domain": "coding",
                "source_metadata": {"category": "coding"},
            }
            for i in range(30)
        ]
        path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
        datasets[suite] = SimpleNamespace(
            suite=suite, queries_path=path, corpus_path=root / "corpus.jsonl"
        )

    state = SimpleNamespace(
        root=root, datasets=datasets, prepared=[], searches=[], failure=None
    )
    preparation = ModuleType("benchmark.preparation")

    class PreparationError(RuntimeError):
        pass

    def ensure_dataset(root_arg, suite):
        assert root_arg == root
        return datasets[suite]

    @contextmanager
    def prepared_benchmark(dataset, *, mode=None, rebuild=False, assume_yes=False):
        state.prepared.append(
            (dataset.suite, mode, rebuild, assume_yes, dict(os.environ))
        )
        if state.failure == "prepare":
            raise PreparationError("Start the local Qdrant service and retry.")

        def search(query, *, user_id, top_k, kind):
            # Both evaluators must use each adapter's single-query public SDK
            # route. A sync batch path fails this assertion.
            assert isinstance(query, str)
            assert user_id == "benchmark"
            assert kind == "skill"
            state.searches.append((dataset.suite, query, top_k))
            if state.failure == dataset.suite:
                raise RuntimeError("https://user:secret@host/?token=secret")
            return [
                SimpleNamespace(
                    score=1.0,
                    skill=SimpleNamespace(
                        id="s1", title="Skill", category="coding", tags=[]
                    ),
                )
            ]

        yield SimpleNamespace(
            memflow=SimpleNamespace(
                search=search,
                _hybrid_search_enabled=mode == "hybrid"
                if mode
                else os.getenv("MEMFLOW_HYBRID_SEARCH_ENABLED") == "on",
                store=SimpleNamespace(
                    _query_instruction="",
                    _emb_model=os.getenv("VECTOR_EMBEDDING_MODEL", ""),
                ),
            ),
            collection_name=f"memflow_bench_{dataset.suite}_fingerprint",
            fingerprint="fingerprint",
            corpus_size=100,
        )

    preparation.PreparationError = PreparationError
    preparation.ensure_dataset = ensure_dataset
    preparation.prepared_benchmark = prepared_benchmark
    monkeypatch.setitem(sys.modules, "benchmark.preparation", preparation)
    monkeypatch.setattr(runner, "_checkout_root", lambda: root)
    return state


def _results(bench):
    return [
        json.loads(path.read_text())
        for path in sorted((bench.root / "results").glob("*.json"))
    ]


def test_default_runs_both_full_query_sets_with_existing_metrics(bench, capsys):
    assert runner.main([]) == 0
    assert [entry[0] for entry in bench.prepared] == ["skillret", "skillreason"]
    assert len(bench.searches) == 60
    results = {r["benchmark_name"]: r for r in _results(bench)}
    for result in results.values():
        assert result["query_bank_stats"] == {
            "num_queries_total": 30,
            "num_queries_evaluated": 30,
            "max_queries": None,
        }
        assert result["corpus_stats"] == {"corpus_size": 100}
        assert result["overall_metrics"]["mrr"] == 1.0
        assert len(result["query_results"]) == 30
        assert result["system_info"]["method"] == "memflow.search"
        assert result["settings"]["executed_path"] == "memflow.search"
        assert result["settings"]["mode"] == "hybrid"
    assert results["skill_ret_bench"]["settings"]["k_values"] == [1, 3, 5, 10]
    assert "category_stratified_metrics" in results["skill_ret_bench"]
    reason = results["skill_reason_bench"]
    assert reason["settings"]["k_values"] == [1, 5, 10, 20]
    assert reason["official_metrics"]["Recall@20"] == 1.0
    assert "domain_stratified_metrics" in reason
    assert {n for suite, _, n in bench.searches if suite == "skillreason"} == {20}
    predictions = list((bench.root / "results").glob("*_predictions.jsonl"))
    assert len(predictions) == 1
    assert [json.loads(line) for line in predictions[0].read_text().splitlines()] == [
        {"query_id": f"q{i}", "retrieved_skill_ids": ["s1"]} for i in range(30)
    ]
    assert "SkillRet Retrieval Evaluation Summary" in capsys.readouterr().out


def test_seeded_sampling_uses_full_query_bank_and_does_not_overwrite(bench):
    random.seed(991)
    before = random.getstate()
    args = ["--sample", "6", "--seed", "7", "--mode", "dense"]
    assert runner.main(args) == 0
    assert runner.main(args) == 0
    expected = random.Random(7).sample([f"q{i}" for i in range(30)], 6)
    assert random.getstate() == before
    results = _results(bench)
    assert len(results) == 4
    for result in results:
        assert result["settings"]["query_ids"] == expected
        assert [q["query_id"] for q in result["query_results"]] == expected
        assert result["settings"]["seed"] == 7
        assert result["settings"]["mode"] == "dense"
        assert result["corpus_stats"]["corpus_size"] == 100


@pytest.mark.parametrize("sample", ["0", "-2", "invalid"])
def test_invalid_sample_exits_before_preparation(bench, sample):
    with pytest.raises(SystemExit) as exc:
        runner.main(["--sample", sample])
    assert exc.value.code == 2
    assert not bench.prepared


def test_oversized_sample_cannot_delete_collection(bench, capsys):
    assert runner.main(["--sample", "31", "--rebuild"]) == 1
    assert not bench.prepared
    assert not (bench.root / "results").exists()
    assert "exceeds the 30 available queries" in capsys.readouterr().err


def test_yes_requires_rebuild_before_preparation(bench, capsys):
    with pytest.raises(SystemExit) as exc:
        runner.main(["--yes"])
    assert exc.value.code == 2
    assert not bench.prepared
    assert "--yes requires --rebuild" in capsys.readouterr().err


@pytest.mark.parametrize("assume_yes", [False, True])
def test_exported_settings_override_dotenv_and_cli_options_are_forwarded(
    bench, monkeypatch, assume_yes
):
    monkeypatch.setenv("MEMFLOW_HYBRID_SEARCH_ENABLED", "off")
    monkeypatch.setenv("VECTOR_EMBEDDING_MODEL", "exported-model")
    before = dict(os.environ)
    args = ["--suite", "skillreason", "--mode", "hybrid", "--rebuild"]
    if assume_yes:
        args.append("--yes")
    assert runner.main(args) == 0
    assert len(bench.prepared) == 1
    suite, mode, rebuild, confirmed, env = bench.prepared[0]
    assert (suite, mode, rebuild) == ("skillreason", "hybrid", True)
    assert confirmed is assume_yes
    assert env["MEMFLOW_HYBRID_SEARCH_ENABLED"] == "off"
    assert env["VECTOR_EMBEDDING_MODEL"] == "exported-model"
    result = _results(bench)[0]
    assert result["settings"]["mode"] == "hybrid"
    assert result["settings"]["embedding_model"] == "exported-model"
    assert dict(os.environ) == before


def test_dotenv_settings_are_restored_after_failure(bench):
    bench.failure = "skillret"
    before = dict(os.environ)
    assert runner.main([]) == 1
    assert dict(os.environ) == before
    assert len(bench.prepared) == 1
    assert not (bench.root / "results").exists()


def test_second_suite_failure_preserves_completed_results_and_redacts_error(
    bench, capsys
):
    bench.failure = "skillreason"
    assert runner.main([]) == 1
    assert [r["benchmark_name"] for r in _results(bench)] == ["skill_ret_bench"]
    assert not list((bench.root / "results").glob("*predictions*"))
    error = capsys.readouterr().err
    assert "skillreason retrieval failed" in error
    assert "secret" not in error


def test_preparation_failure_is_actionable_and_stops_run(bench, capsys):
    bench.failure = "prepare"
    assert runner.main([]) == 1
    assert len(bench.prepared) == 1
    assert "Start the local Qdrant service" in capsys.readouterr().err


def test_invalid_queries_fail_before_rebuild(bench, capsys):
    path = bench.datasets["skillret"].queries_path
    path.write_text('{"query_id":"q1","query":"","skill_ids":["s1"]}\n')
    assert runner.main(["--rebuild"]) == 1
    assert not bench.prepared
    assert "invalid records" in capsys.readouterr().err


def test_help_does_not_resolve_checkout_or_import_preparation(monkeypatch, capsys):
    def forbidden():
        pytest.fail("--help must not resolve a checkout or prepare services")

    monkeypatch.setattr(runner, "_checkout_root", forbidden)
    monkeypatch.setitem(sys.modules, "benchmark.preparation", None)
    with pytest.raises(SystemExit) as exc:
        runner.main(["--help"])
    assert exc.value.code == 0
    assert "--sample" in capsys.readouterr().out


def test_checkout_is_resolved_from_module_not_cwd(tmp_path, monkeypatch):
    root = tmp_path / "source"
    for relative in (
        "pyproject.toml",
        "memflow/manager.py",
        "benchmark/skill_ret_bench/evaluation.py",
        "benchmark/skill_reason_bench/evaluation.py",
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (root / ".git").write_text("gitdir: /elsewhere/worktree\n")
    monkeypatch.setattr(runner, "__file__", str(root / "benchmark/runner.py"))
    monkeypatch.chdir(tmp_path)
    assert runner._checkout_root() == root
    (root / ".git").unlink()
    with pytest.raises(runner.BenchmarkError, match="development checkout"):
        runner._checkout_root()


def test_prediction_write_failure_does_not_leave_success_artifacts(bench, monkeypatch):
    from benchmark.skill_reason_bench import run_retrieval

    def fail(path, predictions):
        Path(path).write_text("partial")
        raise OSError("disk full")

    monkeypatch.setattr(run_retrieval, "write_official_predictions_jsonl", fail)
    assert runner.main(["--suite", "skillreason"]) == 1
    assert not list((bench.root / "results").iterdir())


def test_cli_redacts_real_embedding_batch_fallback_warning(bench, monkeypatch, caplog):
    import httpx

    from memflow.store import QdrantStore, VectorStore

    previous_factory = logging.getLogRecordFactory()
    preparation = sys.modules["benchmark.preparation"]
    original_prepare = preparation.prepared_benchmark
    store = object.__new__(QdrantStore)
    VectorStore.__init__(
        store,
        emb_model="test",
        emb_dim=2,
        emb_api_key="",
        emb_api_base="https://user:url-password@example.test/v1?token=url-token",
        strict_embedding=True,
    )
    requests = []

    async def post(url, *, json, **kwargs):
        requests.append(json["input"])
        request = httpx.Request("POST", url)
        if isinstance(json["input"], list):
            return httpx.Response(400, request=request)
        return httpx.Response(
            200,
            request=request,
            json={"data": [{"embedding": [1.0, 0.0]}]},
        )

    @asynccontextmanager
    async def client():
        yield SimpleNamespace(post=post)

    @contextmanager
    def prepare(dataset, **kwargs):
        assert asyncio.run(store._compute_embs_batch_async(["one", "two"])) == [
            [1.0, 0.0],
            [1.0, 0.0],
        ]
        with original_prepare(dataset, **kwargs) as prepared:
            yield prepared

    monkeypatch.setattr("memflow.store.httpx.AsyncClient", client)
    monkeypatch.setattr(preparation, "prepared_benchmark", prepare)
    with caplog.at_level(logging.WARNING):
        assert runner.main(["--suite", "skillret", "--sample", "1"]) == 0
    assert requests == [["one", "two"], "one", "two"]
    assert "Async batch embedding API failed" in caplog.text
    assert "HTTPStatusError" in caplog.text
    assert "falling back to individual embedding" in caplog.text
    assert "url-password" not in caplog.text
    assert "url-token" not in caplog.text
    assert logging.getLogRecordFactory() is previous_factory


@pytest.mark.parametrize("failure", [None, "skillret"])
def test_cli_redacts_threaded_reranker_diagnostics_and_restores_factory(
    bench,
    monkeypatch,
    caplog,
    failure,
):
    preparation = sys.modules["benchmark.preparation"]
    original_prepare = preparation.prepared_benchmark
    previous_factory = logging.getLogRecordFactory()
    bench.failure = failure
    with (bench.root / ".env").open("a") as env_file:
        env_file.write("RERANKER_CE_API_KEY=configured-secret\n")

    @contextmanager
    def prepare(dataset, **kwargs):
        with original_prepare(dataset, **kwargs) as prepared:
            original_search = prepared.memflow.search

            def search(*args, **kwargs):
                # Created after CLI entry, on the evaluator's worker thread.
                logger = logging.getLogger("memflow.reranker.new_child")
                try:
                    raise RuntimeError(
                        "request https://user:rerank-password@example.test/?token=rerank-token "
                        "failed with " + os.environ["RERANKER_CE_API_KEY"]
                    )
                except RuntimeError as exc:
                    logger.warning(
                        "Reranker failed (%s); keeping original ranking",
                        exc,
                        exc_info=True,
                        stack_info=True,
                    )
                return original_search(*args, **kwargs)

            prepared.memflow.search = search
            yield prepared

    monkeypatch.setattr(preparation, "prepared_benchmark", prepare)
    with caplog.at_level(logging.WARNING):
        assert runner.main(["--suite", "skillret", "--sample", "1"]) == (
            1 if failure else 0
        )
    assert "Reranker failed" in caplog.text
    assert "keeping original ranking" in caplog.text
    assert "RuntimeError" in caplog.text
    assert "Traceback" in caplog.text
    assert "Stack" in caplog.text
    for secret in ("rerank-password", "rerank-token", "configured-secret"):
        assert secret not in caplog.text
    records = [r for r in caplog.records if r.name == "memflow.reranker.new_child"]
    assert records and all(r.exc_info is None and r.args == () for r in records)
    assert logging.getLogRecordFactory() is previous_factory
