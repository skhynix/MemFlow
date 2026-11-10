# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in benchmark lifecycle check with real Qdrant and real embeddings.

Set MEMFLOW_TEST_QDRANT_URL and MEMFLOW_TEST_EMBEDDING_URL (API base), with
MEMFLOW_TEST_EMBEDDING_MODEL and MEMFLOW_TEST_EMBEDDING_DIMENSIONS as needed.
Only unique fixture corpus collections created by this test are removed.
"""

import hashlib
import json
import os
from uuid import uuid4

import pytest
from qdrant_client import QdrantClient, models

from benchmark import runner
from memflow.store import QdrantStore

QDRANT_URL = os.environ.get("MEMFLOW_TEST_QDRANT_URL")
EMBEDDING_URL = os.environ.get("MEMFLOW_TEST_EMBEDDING_URL")
pytestmark = pytest.mark.skipif(
    not QDRANT_URL or not EMBEDDING_URL,
    reason="requires real Qdrant and embedding services",
)


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _fixture_datasets(root, unique):
    descriptions = [
        ("python", "Run Python pytest tests and diagnose test failures."),
        ("docker", "Build Docker containers and inspect container logs."),
        ("git", "Inspect Git changes and create a focused commit."),
    ]
    paths = {}
    for suite in ("skillret", "skillreason"):
        ids = [f"{unique}_{suite}_{name}" for name, _ in descriptions]
        if suite == "skillret":
            base = root / "benchmark/skill_ret_bench/data/SKILLRET/data"
            corpus = base / "skills/test.jsonl"
            queries = base / "queries/test.jsonl"
            rows = [
                {"id": sid, "name": name, "skill_md": text, "major": "software"}
                for sid, (name, text) in zip(ids, descriptions)
            ]
            query_rows = [
                {"id": f"q{i}", "query": text, "skill_ids": [sid]}
                for i, (sid, (_, text)) in enumerate(zip(ids, descriptions))
            ]
        else:
            base = root / "benchmark/skill_reason_bench/data/skillreason-bench/data"
            corpus, queries = base / "skills.jsonl", base / "queries.jsonl"
            rows = [
                {"skill_id": sid, "name": name, "body": text}
                for sid, (name, text) in zip(ids, descriptions)
            ]
            query_rows = [
                {
                    "query_id": f"q{i}",
                    "query": text,
                    "positive_ids": [sid],
                    "domain": "software",
                }
                for i, (sid, (_, text)) in enumerate(zip(ids, descriptions))
            ]
        _write_jsonl(corpus, rows)
        _write_jsonl(queries, query_rows)
        if suite == "skillreason":
            (base / "stats.json").write_text(
                json.dumps(
                    {
                        "sha256": {
                            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in (corpus, queries)
                        }
                    }
                ),
                encoding="utf-8",
            )
        paths[suite] = ids
    return paths


def test_live_full_sample_reuse_resume_and_rebuild(tmp_path, monkeypatch, capsys):
    unique = uuid4().hex
    ids = _fixture_datasets(tmp_path, unique)
    monkeypatch.setattr(runner, "_checkout_root", lambda: tmp_path)
    for key, value in {
        "QDRANT_BASE_URL": QDRANT_URL,
        "QDRANT_COLLECTION_NAME": f"unrelated_{unique}",
        "QDRANT_DISTANCE": "Cosine",
        "QDRANT_INDEX_TYPE": "hnsw",
        "VECTOR_EMBEDDING_API_BASE": EMBEDDING_URL,
        "VECTOR_EMBEDDING_MODEL": os.environ.get(
            "MEMFLOW_TEST_EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-0.6B"
        ),
        "VECTOR_EMBEDDING_DIMENSIONS": os.environ.get(
            "MEMFLOW_TEST_EMBEDDING_DIMENSIONS", "1024"
        ),
        "VECTOR_EMBEDDING_MAX_TOKENS": "8192",
        "MEMFLOW_RERANKER_PIPELINE": "none",
        "MEMFLOW_HYBRID_SEARCH_ENABLED": "off",
        "QDRANT_SPARSE_MODEL": "Qdrant/bm25",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("VECTOR_EMBEDDING_QUERY_INSTRUCTION", raising=False)
    added = []
    original_add = QdrantStore.add_async

    async def track_add(store, records, **kwargs):
        added.extend(record.id for record in records)
        return await original_add(store, records, **kwargs)

    monkeypatch.setattr(QdrantStore, "add_async", track_add)
    client = QdrantClient(url=QDRANT_URL)
    created = set()
    original_create = QdrantClient.create_collection

    def track_create(client, collection_name, *args, **kwargs):
        assert collection_name.startswith("memflow_bench_")
        result = original_create(client, collection_name, *args, **kwargs)
        created.add(collection_name)
        return result

    monkeypatch.setattr(QdrantClient, "create_collection", track_create)

    def run(args):
        before = set((tmp_path / "results").glob("*.json"))
        assert runner.main(args) == 0, capsys.readouterr()
        return [
            json.loads(p.read_text())
            for p in sorted(set((tmp_path / "results").glob("*.json")) - before)
        ]

    try:
        full = run([])
        assert len(full) == 2
        assert len(added) == 6
        collections = {
            p["benchmark_name"]: p["settings"]["collection_name"] for p in full
        }
        for payload in full:
            assert payload["query_bank_stats"]["num_queries_evaluated"] == 3
            assert payload["corpus_stats"]["corpus_size"] == 3
            assert payload["settings"]["mode"] == "dense"
            assert payload["query_results"]
            assert all(row["retrieved"] for row in payload["query_results"])
            info = client.get_collection(payload["settings"]["collection_name"])
            assert set(info.config.params.vectors) == {"dense"}
            assert set(info.config.params.sparse_vectors) == {"sparse"}
        assert len(list((tmp_path / "results").glob("*_predictions.jsonl"))) == 1

        sampled = run(["--mode", "hybrid", "--sample", "2", "--seed", "7"])
        assert len(added) == 6, "changing query mode must not embed documents again"
        for payload in sampled:
            assert (
                payload["settings"]["collection_name"]
                == collections[payload["benchmark_name"]]
            )
            assert payload["settings"]["mode"] == "hybrid"
            assert payload["query_bank_stats"]["num_queries_evaluated"] == 2
            assert all(row["retrieved"] for row in payload["query_results"])

        name = collections["skill_ret_bench"]
        client.delete(
            name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="id", match=models.MatchValue(value=ids["skillret"][0])
                        )
                    ]
                )
            ),
            wait=True,
        )
        assert client.count(name, exact=True).count == 2
        run(["--suite", "skillret", "--sample", "1"])
        assert added[6:] == [ids["skillret"][0]]

        capsys.readouterr()
        run(["--suite", "skillret", "--sample", "1", "--rebuild", "--yes"])
        output = capsys.readouterr()
        assert name in output.out + output.err
        assert "rebuild" in (output.out + output.err).lower()
        assert len(added) == 10
        assert client.count(name, exact=True).count == 3
        assert not client.collection_exists(f"unrelated_{unique}")

        queries = (
            tmp_path / "benchmark/skill_ret_bench/data/SKILLRET/data/queries/test.jsonl"
        )
        with queries.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "id": "missing-gold",
                        "query": "A missing skill",
                        "skill_ids": [f"{unique}_absent"],
                    }
                )
                + "\n"
            )
        artifacts = set((tmp_path / "results").iterdir())
        assert (
            runner.main(["--suite", "skillret", "--sample", "1", "--rebuild", "--yes"])
            == 1
        )
        assert client.count(name, exact=True).count == 3
        assert len(added) == 10
        assert set((tmp_path / "results").iterdir()) == artifacts
    finally:
        for name in created:
            client.delete_collection(name)
        client.close()
