# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Offline regression tests for the SkillFeed benchmark harness.

Fixtures are three verbatim lines from the dataset (one ``matched``, two
``persona_counterfactual`` samples sharing one task description) — see
tests/fixtures/skillfeed/. No test touches Qdrant, embeddings, or MemMachine.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmark import install_benchmark
from benchmark.skill_feed_bench import run_retrieval
from benchmark.skill_feed_bench.adapter import (
    MemFlowSkillFeedAdapter,
    collect_corpus_skills,
    load_skillfeed_queries,
    normalize_skillfeed_query,
    normalize_skillfeed_skill,
    query_text_from_task,
    seed_skillfeed_corpus,
)
from benchmark.skill_feed_bench.evaluation import (
    build_flip_report,
    compute_binary_ir_metrics,
    compute_hard_negative_metrics,
    evaluate_skillfeed_queries,
)
from memflow.models import SearchResult, skill_search_text
from tests.fakes import FakeSkillStore

FIXTURE = Path(__file__).parent / "fixtures" / "skillfeed" / "test_samples.jsonl"


@pytest.fixture
def samples() -> list[dict]:
    return [json.loads(line) for line in FIXTURE.read_text().splitlines() if line]


@pytest.fixture
def memflow(clean_env):
    from memflow import MemFlow

    return MemFlow(store=FakeSkillStore(), use_env=False)


# --- corpus conversion -------------------------------------------------------


def test_skill_conversion_namespaces_ids_and_indexes_body(samples) -> None:
    raw = samples[0]["ground_truth_skill"]
    record = normalize_skillfeed_skill(raw)

    assert record.id == f"skillfeed:{raw['skill_id']}"
    assert record.title == raw["skill_name"]
    assert record.content == raw["skill_body_excerpt"]
    assert record.category == raw["skill_category"]

    from benchmark.skill_feed_bench.adapter import skillfeed_record_to_skill

    skill = skillfeed_record_to_skill(record, user_id="skillfeed-benchmark")
    text = skill_search_text(skill)
    assert raw["skill_description"] in text
    # A phrase from deep inside the body (beyond title/description).
    assert record.content[500:560].strip() in text


def test_corpus_modes_dedupe_by_first_occurrence(samples) -> None:
    full = collect_corpus_skills(samples, corpus_mode="gt+hardneg")
    gt_only = collect_corpus_skills(samples, corpus_mode="gt")

    # Fixture: 15 mentions (3 golds + 12 hard negatives) collapse to 9
    # unique skills — one gold doubles as another sample's hard negative.
    assert len(gt_only) == 3
    assert len(full) == 9
    # GT-only corpus is a subset of the full one, same IDs, same order.
    assert list(gt_only)[:1] == list(full)[:1]
    # A skill that is gold in one sample stays the gold record when it also
    # appears as another sample's hard negative (first occurrence wins).
    for sample in samples:
        gold_id = f"skillfeed:{sample['ground_truth_skill']['skill_id']}"
        assert (
            full[gold_id][0].content
            == (sample["ground_truth_skill"]["skill_body_excerpt"])
        )


def test_corpus_mode_validation(samples) -> None:
    with pytest.raises(ValueError, match="corpus_mode"):
        collect_corpus_skills(samples, corpus_mode="everything")


# --- query conversion --------------------------------------------------------


def test_queries_use_description_and_namespaced_gold(samples) -> None:
    queries = load_skillfeed_queries(FIXTURE)

    assert len(queries) == 3
    assert [q.label_type for q in queries] == [
        "matched",
        "persona_counterfactual",
        "persona_counterfactual",
    ]
    first = queries[0]
    # Query text is the whitespace-normalized task description.
    assert first.query == " ".join(samples[0]["task"]["description"].split())
    assert first.relevant_skill_ids == [
        f"skillfeed:{samples[0]['ground_truth_skill']['skill_id']}"
    ]
    # Binary qrels: exactly one gold per sample.
    assert all(len(q.relevant_skill_ids) == 1 for q in queries)
    assert all(len(q.hard_negative_skill_ids) == 4 for q in queries)


def test_label_filter_and_core_requirements_compose(samples) -> None:
    counterfactual = load_skillfeed_queries(
        FIXTURE, label_filter="persona_counterfactual"
    )
    assert len(counterfactual) == 2
    # The counterfactual pair shares one task description (that is the point).
    assert counterfactual[0].query == counterfactual[1].query
    assert counterfactual[0].relevant_skill_ids != counterfactual[1].relevant_skill_ids

    with_req = load_skillfeed_queries(
        FIXTURE, include_core_requirements=True, max_queries=1
    )
    base = load_skillfeed_queries(FIXTURE, max_queries=1)
    assert with_req[0].query.startswith(base[0].query)
    assert "Requirements:" in with_req[0].query
    assert with_req[0].query != base[0].query

    with pytest.raises(ValueError, match="label_filter"):
        load_skillfeed_queries(FIXTURE, label_filter="bogus")


def test_query_from_incomplete_sample_is_dropped() -> None:
    assert normalize_skillfeed_query({"sample_id": "s", "task": {}}) is None
    assert (
        normalize_skillfeed_query(
            {"sample_id": "", "task": {"description": "x"}, "ground_truth_skill": {}}
        )
        is None
    )
    # No core requirements -> description unchanged (no trailing "Requirements:").
    assert (
        query_text_from_task({"description": "do it"}, include_core_requirements=True)
        == "do it"
    )


# --- corpus seeding ----------------------------------------------------------


def test_seed_corpus_then_reuse_and_clear(memflow, tmp_path) -> None:
    stats = asyncio.run(
        seed_skillfeed_corpus(
            memflow,
            user_id="skillfeed-benchmark",
            test_jsonl_path=FIXTURE,
            batch_size=4,
            use_sync=True,
        )
    )
    assert stats.num_samples == 3
    assert stats.num_records == 9
    assert stats.num_deduplicated == 15 - 9  # 3 golds + 12 hard-negative mentions
    assert stats.num_seeded == 9
    assert stats.num_partial_bodies == 0
    assert stats.active_corpus_size == 9
    assert memflow.store.count(user_id="skillfeed-benchmark") == 9

    # Second run reuses by ID; no duplicate writes.
    again = asyncio.run(
        seed_skillfeed_corpus(
            memflow,
            user_id="skillfeed-benchmark",
            test_jsonl_path=FIXTURE,
            use_sync=True,
        )
    )
    assert again.num_reused == 9
    assert again.num_seeded == 0

    # Clear removes only corpus IDs, foreign records survive.
    memflow.store.add(
        __import__("memflow").SkillRecord(
            id="foreign", title="keep", content="x", user_id="skillfeed-benchmark"
        )
    )
    cleared = asyncio.run(
        seed_skillfeed_corpus(
            memflow,
            user_id="skillfeed-benchmark",
            test_jsonl_path=FIXTURE,
            corpus_mode="gt",
            clear_existing=True,
            use_sync=True,
        )
    )
    assert cleared.num_deleted == 3  # only the 3 gold IDs are in scope
    assert memflow.store.get("foreign") is not None
    assert cleared.num_seeded == 3

    with pytest.raises(ValueError, match="corpus_mode"):
        asyncio.run(
            seed_skillfeed_corpus(
                memflow, user_id="u", test_jsonl_path=FIXTURE, corpus_mode="nope"
            )
        )


# --- adapter search wiring ----------------------------------------------------


class RecordingMemFlow:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def search(self, query, **kwargs):
        self.calls.append({"query": query, **kwargs})
        return [SearchResult(skill=_skill("skillfeed:gold"), score=0.5)]


def _skill(skill_id: str):
    from memflow import SkillRecord

    return SkillRecord(id=skill_id, title=skill_id, content="body")


def test_adapter_passes_store_user_and_rerank_per_call() -> None:
    memflow = RecordingMemFlow()
    adapter = MemFlowSkillFeedAdapter(
        memflow=memflow,  # type: ignore[arg-type]
        user_id="skillfeed-benchmark",
        corpus_size=9,
        backend="qdrant",
    )

    results = adapter.retrieve("task", k=7, rerank=False)
    call = memflow.calls[0]
    assert call == {
        "query": "task",
        "user_id": "skillfeed-benchmark",
        "top_k": 7,
        "kind": "skill",
        "rerank": False,
    }
    assert results[0]["skill_id"] == "skillfeed:gold"

    # The reranked condition differs only in the rerank flag.
    adapter.retrieve("task2", k=3, rerank=True)
    assert memflow.calls[1]["rerank"] is True


# --- evaluation ---------------------------------------------------------------


def test_hard_negative_metrics_ranks_and_outrank_rules() -> None:
    ids = ["hn-a", "other", "gold"]
    metrics = compute_hard_negative_metrics(
        retrieved_ids=ids,
        relevant_ids={"gold"},
        hard_negative_ids={"hn-a", "hn-b"},
        k_values=[1, 3],
    )
    assert metrics["gold_rank"] == 3
    assert metrics["hard_negative_rank"] == 1
    assert metrics["selected_at_k"] == {"1": 1.0, "3": 1.0}
    # Hard negative at rank 1 beats gold at rank 3 within k=3; at k=1 the
    # hard negative is in top-1 while gold is outside -> still outranks.
    assert metrics["outranks_gold_at_k"] == {"1": 1.0, "3": 1.0}

    # Gold first: no outrank even though a hard negative appears later.
    good = compute_hard_negative_metrics(["gold", "hn-a"], {"gold"}, {"hn-a"}, [1, 2])
    assert good["outranks_gold_at_k"] == {"1": 0.0, "2": 0.0}

    # Gold never retrieved inside the cutoff: coverage flag set.
    miss = compute_hard_negative_metrics(["hn-a", "other"], {"gold"}, {"hn-a"}, [2])
    assert miss["out_of_coverage"] is True
    assert miss["outranks_gold_at_k"] == {"2": 1.0}


def test_binary_metrics_single_gold_exact_values() -> None:
    metrics = compute_binary_ir_metrics(
        retrieved_ids=["a", "gold", "b"], relevant_ids=["gold"], k_values=[1, 3]
    )
    assert metrics["hit_at_k"] == {"1": 0.0, "3": 1.0}
    assert metrics["recall_at_k"] == {"1": 0.0, "3": 1.0}
    assert metrics["reciprocal_rank"] == pytest.approx(1 / 2)
    # nDCG@3 with one gold at rank 2: discount(2) / discount(1).
    import math

    expected = (1 / math.log2(3)) / (1 / math.log2(2))
    assert metrics["ndcg_at_k"]["3"] == pytest.approx(expected)


class ScriptedAdapter:
    """Returns gold at a scripted rank; records per-call rerank args."""

    def __init__(self, gold_rank: int) -> None:
        self.gold_rank = gold_rank
        self.calls: list[dict] = []

    def retrieve(self, query, k, *, rerank):
        self.calls.append({"rerank": rerank})
        gold = {"skill_id": "skillfeed:gold", "title": "g", "category": "c", "score": 1}
        filler = {
            "skill_id": "skillfeed:hn-a",
            "title": "h",
            "category": "c",
            "score": 0.5,
        }
        ordered = [dict(filler)] * self.gold_rank + [dict(gold)] + [dict(filler)]
        return ordered[:k]

    def get_system_name(self):
        return "scripted"

    def get_system_info(self):
        return {}


def _tiny_query(label: str = "matched"):
    from benchmark.skill_feed_bench.adapter import SkillFeedQuery

    return SkillFeedQuery(
        sample_id=f"s-{label}",
        query="do the task",
        relevant_skill_ids=["skillfeed:gold"],
        hard_negative_skill_ids=["skillfeed:hn-a"],
        label_type=label,
    )


def test_evaluate_stratifies_labels_and_respects_conditions() -> None:
    queries = [_tiny_query("matched"), _tiny_query("persona_counterfactual")]
    adapter = ScriptedAdapter(gold_rank=1)

    result = evaluate_skillfeed_queries(adapter, queries, [1, 3], rerank=False)

    # One retrieval per query; the rerank flag follows the condition.
    assert len(adapter.calls) == 2
    assert all(c["rerank"] is False for c in adapter.calls)
    assert set(result.label_stratified_metrics) == {
        "matched",
        "persona_counterfactual",
    }
    assert result.overall_metrics["hit_at_k"]["1"] == 0.0  # gold at rank 2
    assert result.overall_metrics["hit_at_k"]["3"] == 1.0
    assert result.hard_negative_metrics["hard_negative_outranks_gold_at_k"]["3"] == 1.0


def test_flip_report_counts_improvements_and_unshared() -> None:
    def sample_results(entries):
        return [
            {
                "sample_id": sid,
                "label_type": label,
                "relevant_skill_ids": [gold],
                "retrieved": [{"skill_id": sid_id} for sid_id in order],
                "metrics": {"hard_negative": {"gold_rank": rank}},
            }
            for sid, label, gold, order, rank in entries
        ]

    baseline = sample_results(
        [
            ("s1", "matched", "g1", ["x", "g1"], 2),
            ("s2", "persona_counterfactual", "g2", ["x", "y", "g2"], 3),
            ("s3", "matched", "g3", ["g3"], 1),
        ]
    )
    augmented = sample_results(
        [
            ("s1", "matched", "g1", ["g1", "x"], 1),  # improved
            ("s2", "persona_counterfactual", "g2", ["g2"], 1),  # improved
            ("s3", "matched", "g3", [], None),  # regressed out of coverage
            ("s4-only-aug", "matched", "g4", [], None),  # unshared
        ]
    )

    report = build_flip_report(baseline, augmented)
    assert report["num_compared"] == 3
    assert report["num_improved"] == 2
    assert report["num_regressed"] == 1
    assert report["num_skipped_unshared"] == 1
    assert report["by_label"]["persona_counterfactual"]["improved"] == 1
    improved_ids = {e["sample_id"] for e in report["flips_improved"]}
    assert improved_ids == {"s1", "s2"}
    # s1 (2->1) and s2 (3->1) have finite deltas; s3 regressed out of
    # coverage (rank None), so it flips the tally but has no finite delta.
    assert report["num_rank_comparable"] == 2
    # s1: 2->1 (+1), s2: 3->1 (+2)  ->  mean 1.5
    assert report["mean_rank_delta"] == pytest.approx(1.5)


def test_flip_report_mean_ignores_both_missing_pairs() -> None:
    def sample_results(entries):
        return [
            {
                "sample_id": sid,
                "label_type": "matched",
                "relevant_skill_ids": ["g"],
                "retrieved": [{"skill_id": sid_id} for sid_id in order],
                "metrics": {"hard_negative": {"gold_rank": rank}},
            }
            for sid, order, rank in entries
        ]

    # One rank-comparable pair plus out-of-coverage pairs on both sides —
    # the real-run shape where gold falls outside the retrieval window in
    # every condition. inf - inf must not poison the mean to nan.
    baseline = sample_results(
        [("ok", ["g"], 1), ("gone", [], None), ("gone2", [], None)]
    )
    augmented = sample_results(
        [("ok", ["x", "g"], 2), ("gone", [], None), ("gone2", [], None)]
    )

    report = build_flip_report(baseline, augmented)
    mean = report["mean_rank_delta"]
    assert mean is not None and mean == mean  # not nan
    assert mean == pytest.approx(-1.0)
    assert report["num_rank_comparable"] == 1
    assert report["num_compared"] == 3
    assert report["flips_regressed"][0]["sample_id"] == "ok"


def test_flip_report_mean_none_without_comparable_pairs() -> None:
    results = [
        {
            "sample_id": "gone",
            "label_type": "matched",
            "relevant_skill_ids": ["g"],
            "retrieved": [],
            "metrics": {"hard_negative": {"gold_rank": None}},
        }
    ]
    report = build_flip_report(results, results)
    assert report["mean_rank_delta"] is None
    assert report["num_rank_comparable"] == 0
    assert report["num_unchanged"] == 1


# --- installer ----------------------------------------------------------------


def test_skillfeed_installer_forwards_force(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        sys, "argv", ["install_benchmark", "skill_feed_bench", "--force"]
    )
    monkeypatch.setattr(
        install_benchmark,
        "install_skill_feed_bench",
        lambda **kwargs: calls.append(kwargs),
    )
    assert install_benchmark.main() == 0
    assert calls == [{"force": True}]


def test_all_installs_skillfeed_too(monkeypatch) -> None:
    order = []
    monkeypatch.setattr(sys, "argv", ["install_benchmark", "all"])
    monkeypatch.setattr(
        install_benchmark,
        "install_skill_ret_bench",
        lambda **kwargs: order.append("skillret"),
    )
    monkeypatch.setattr(
        install_benchmark,
        "install_skill_feed_bench",
        lambda **kwargs: order.append("skillfeed"),
    )
    assert install_benchmark.main() == 0
    assert order == ["skillret", "skillfeed"]


def test_installer_downloads_only_test_jsonl_size_guarded(
    monkeypatch, tmp_path
) -> None:
    """A truncated/error-page download must not be left as installed data."""
    target = tmp_path / "benchmark" / "skill_feed_bench" / "data" / "SkillFeed"
    # install_skill_feed_bench() reads the module-global __file__ at call time
    # to find the project root; pointing it into tmp_path keeps the real
    # repo's data dir untouched.
    monkeypatch.setattr(
        install_benchmark,
        "__file__",
        str(tmp_path / "benchmark" / "install_benchmark.py"),
    )

    def fake_retrieve(url, filename):
        assert url.endswith("ggotlogg/SkillFeed/resolve/main/test.jsonl")
        Path(filename).write_bytes(b"<html>error</html>")

    monkeypatch.setattr(install_benchmark.urllib.request, "urlretrieve", fake_retrieve)
    with pytest.raises(SystemExit, match="only"):
        install_benchmark.install_skill_feed_bench()
    final = target / "test.jsonl"
    assert not final.exists()
    assert not (target / "test.jsonl.part").exists()


def test_installer_skips_healthy_existing_file(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        install_benchmark,
        "__file__",
        str(tmp_path / "benchmark" / "install_benchmark.py"),
    )
    existing = tmp_path / "benchmark" / "skill_feed_bench" / "data" / "SkillFeed"
    existing.mkdir(parents=True)
    (existing / "test.jsonl").write_bytes(b"x" * install_benchmark.SKILLFEED_MIN_BYTES)

    def forbidden(*args, **kwargs):
        raise AssertionError("healthy install must not redownload")

    monkeypatch.setattr(install_benchmark.urllib.request, "urlretrieve", forbidden)
    install_benchmark.install_skill_feed_bench()


# --- runner guards -------------------------------------------------------------


def _retrieval_args(**overrides):
    base = {
        "conditions": ["all"],
        "k_values": [1, 5, 10],
        "label_filter": None,
        "include_core_requirements": False,
        "retrieval_mode": "dense",
        "max_queries": None,
        "results_dir": Path("/tmp/unused"),
        "results_filename": None,
        "test_jsonl_path": FIXTURE,
        "user_id": "skillfeed-benchmark",
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def test_runner_refuses_silently_degraded_conditions(monkeypatch, clean_env) -> None:
    """Rerank selected without a configured pipeline -> duplicate conditions."""
    monkeypatch.setenv("MEMFLOW_RERANKER_PIPELINE", "none")
    # main() reloads the repo .env with override=True; a developer-local
    # reranker setting there must not defeat the guard under test
    # (same isolation skill_ret/skill_reason runner tests apply).
    monkeypatch.setattr(run_retrieval, "_load_env_file", lambda *_: None)
    monkeypatch.setattr(
        run_retrieval,
        "_parse_args",
        lambda: _retrieval_args(conditions=["dense_rerank"]),
    )
    with pytest.raises(SystemExit, match="MEMFLOW_RERANKER_PIPELINE"):
        run_retrieval.main()


def test_probe_reranker_exits_when_pipeline_degrades_to_noop() -> None:
    from memflow.reranker import NoopReranker

    noop = SimpleNamespace(_get_rerank_pipeline=lambda: NoopReranker())
    with pytest.raises(SystemExit, match="NoopReranker"):
        run_retrieval._probe_reranker(noop)

    none_pipeline = SimpleNamespace(_get_rerank_pipeline=lambda: None)
    with pytest.raises(SystemExit, match="NoopReranker"):
        run_retrieval._probe_reranker(none_pipeline)

    # A real pipeline object passes (identity does not matter offline).
    run_retrieval._probe_reranker(
        SimpleNamespace(_get_rerank_pipeline=lambda: object())
    )


def test_runner_condition_resolution() -> None:
    assert run_retrieval._resolve_conditions(["all"]) == [
        "dense",
        "dense_rerank",
    ]
    # Order-preserving dedupe so a repeated condition cannot overwrite a file.
    assert run_retrieval._resolve_conditions(
        ["dense_rerank", "dense", "dense_rerank"]
    ) == [
        "dense_rerank",
        "dense",
    ]
