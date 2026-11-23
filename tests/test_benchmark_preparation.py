# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Preparation refuses incomplete data and reuses only compatible collections."""

import dataclasses
import json
from types import SimpleNamespace

import pytest

from benchmark import preparation as prep


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.fixture
def dataset(tmp_path):
    corpus = tmp_path / "skills.jsonl"
    queries = tmp_path / "queries.jsonl"
    write_jsonl(
        corpus,
        [
            {"id": "a", "name": "A", "skill_md": "first document"},
            {"id": "b", "name": "B", "skill_md": "second document"},
        ],
    )
    write_jsonl(queries, [{"id": "q", "query": "first", "skill_ids": ["a"]}])
    return prep.Dataset("skillret", corpus, queries)


@pytest.fixture
def config(monkeypatch):
    for name in (
        "QDRANT_DISTANCE",
        "QDRANT_INDEX_TYPE",
        "QDRANT_INDEX_M",
        "QDRANT_INDEX_EF_CONSTRUCT",
        "QDRANT_SPARSE_MODEL",
        "VECTOR_EMBEDDING_MAX_TOKENS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("VECTOR_EMBEDDING_API_BASE", "http://embedding/v1")
    monkeypatch.setenv("VECTOR_EMBEDDING_DIMENSIONS", "3")
    return prep._document_config()


@pytest.fixture
def backend(monkeypatch, config):
    state = SimpleNamespace(
        collections={},
        stores=[],
        seeded=[],
        deleted=[],
        probes=0,
        fail_probe=False,
        fail_sparse=False,
        omit=False,
    )
    sanitize = prep.QdrantStore._sanitize_content

    class Store:
        _sanitize_content = staticmethod(sanitize)

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self._collection_name = kwargs["collection_name"]
            self._client = self
            self.closed = False
            state.stores.append(self)

        def collection_exists(self, name):
            return name in state.collections

        def get_collection(self, name):
            item = state.collections[name]
            return SimpleNamespace(
                config=SimpleNamespace(
                    params=SimpleNamespace(
                        vectors=item["dense"], sparse_vectors=item["sparse"]
                    ),
                    hnsw_config=item["index"],
                )
            )

        def create_collection(
            self, *, collection_name, vectors_config, sparse_vectors_config, hnsw_config
        ):
            state.collections[collection_name] = {
                "dense": vectors_config,
                "sparse": sparse_vectors_config,
                "index": hnsw_config,
                "records": {},
            }

        def create_payload_index(self, **kwargs):
            pass

        def delete_collection(self, name):
            state.deleted.append(name)
            del state.collections[name]

        def list_ids(self, user_id=None):
            return [
                key
                for key, record in state.collections[self._collection_name][
                    "records"
                ].items()
                if user_id is None or record.user_id == user_id
            ]

        def count(self):
            return len(self.list_ids())

        def _get_sparse_model(self):
            if state.fail_sparse:
                raise ImportError("sparse unavailable")

        def _compute_emb(self, text, *, is_query):
            assert is_query  # Complete reuse never embeds a document.
            state.probes += 1
            if state.fail_probe:
                raise RuntimeError("embedding unavailable")
            return [1.0, 0.0, 0.0]

        async def add_async(self, records, **kwargs):
            state.seeded.extend(record.id for record in records)
            if not state.omit:
                state.collections[self._collection_name]["records"].update(
                    (record.id, record) for record in records
                )
            return len(records)

        def close(self):
            self.closed = True

    monkeypatch.setattr(prep, "QdrantStore", Store)
    monkeypatch.setattr(prep, "MemFlow", lambda **kwargs: SimpleNamespace(**kwargs))
    return state


@pytest.mark.parametrize(
    "value, expected", [(None, 32768), ("", 32768), ("1024", 1024)]
)
def test_document_config_uses_shared_embedding_budget(
    config, monkeypatch, value, expected
):
    if value is not None:
        monkeypatch.setenv("VECTOR_EMBEDDING_MAX_TOKENS", value)
    assert prep._document_config()["max_tokens"] == expected


@pytest.mark.parametrize("value", ["0", "-1", "invalid"])
def test_invalid_embedding_budget_aborts_before_store(
    dataset, backend, monkeypatch, value
):
    monkeypatch.setenv("VECTOR_EMBEDDING_MAX_TOKENS", value)
    with pytest.raises(prep.PreparationError, match="VECTOR_EMBEDDING_MAX_TOKENS"):
        with prep.prepared_benchmark(dataset):
            pytest.fail("must not evaluate")
    assert backend.stores == []


def test_fingerprint_uses_text_metadata_and_document_settings(
    dataset, config, monkeypatch
):
    original, ids = prep._fingerprint(dataset, config)
    assert ids == {"a", "b"}
    monkeypatch.setenv("VECTOR_EMBEDDING_API_KEY", "secret")
    monkeypatch.setenv("VECTOR_EMBEDDING_QUERY_INSTRUCTION", "query instruction")
    monkeypatch.setenv("MEMFLOW_HYBRID_SEARCH_ENABLED", "on")
    monkeypatch.setenv("MEMFLOW_RERANKER_PIPELINE", "llm")
    assert prep._fingerprint(dataset, prep._document_config())[0] == original
    for key, value in (
        ("dimensions", 4),
        ("embedding_model", "other"),
        ("max_tokens", 10),
        ("embedding_strategy", "sdk-async-batch-v1"),
        ("sparse_model", "other"),
        ("hnsw_m", 32),
    ):
        assert prep._fingerprint(dataset, {**config, key: value})[0] != original
    rows = [json.loads(line) for line in dataset.corpus_path.read_text().splitlines()]
    write_jsonl(dataset.corpus_path, rows[::-1])
    assert prep._fingerprint(dataset, config)[0] == original
    rows[0]["skill_md"] = "different document"
    write_jsonl(dataset.corpus_path, rows)
    assert prep._fingerprint(dataset, config)[0] != original


def test_endpoint_identity_excludes_credentials_and_query_secrets():
    assert (
        prep._endpoint_identity(
            "https://user:password@example.com:443/v1/?token=secret#fragment"
        )
        == "https://example.com:443/v1"
    )


@pytest.mark.parametrize(
    "contents",
    [
        '{"id":"x"',
        "version https://git-lfs.github.com/spec/v1\n",
        "[]\n",
        "",
        '{"id":"","skill_md":"x"}\n',
        '{"id":"x","skill_md":"x"}\n{"id":"x","skill_md":"y"}\n',
    ],
)
def test_invalid_corpus_aborts_before_store(dataset, config, backend, contents):
    dataset.corpus_path.write_text(contents)
    with pytest.raises(prep.PreparationError):
        with prep.prepared_benchmark(dataset):
            pytest.fail("must not evaluate")
    assert backend.stores == []


def test_seed_complete_reuse_and_mode_share_collection(dataset, backend):
    with prep.prepared_benchmark(dataset, mode="dense") as first:
        name = first.collection_name
        assert first.corpus_size == 2
        assert first.memflow.hybrid_search is False
    assert backend.seeded == ["a", "b"]
    backend.seeded.clear()
    with prep.prepared_benchmark(dataset, mode="hybrid") as second:
        assert second.collection_name == name
        assert second.memflow.hybrid_search is True
    assert backend.seeded == []
    assert all(
        store.closed and store.kwargs["strict_embedding"] is True
        for store in backend.stores
    )
    assert set(backend.collections[name]["dense"]) == {"dense"}
    assert set(backend.collections[name]["sparse"]) == {"sparse"}


@pytest.mark.parametrize("suite", ["skillret", "skillreason"])
def test_long_corpus_content_is_preserved_and_fingerprinted(
    dataset, backend, monkeypatch, suite
):
    monkeypatch.setenv("VECTOR_EMBEDDING_MAX_TOKENS", "8")
    content = "full skill content\n" * 8000
    id_key = "id" if suite == "skillret" else "skill_id"
    content_key = "skill_md" if suite == "skillret" else "body"
    gold_key = "skill_ids" if suite == "skillret" else "positive_ids"
    row = {id_key: "a", "name": "A", content_key: content}
    write_jsonl(dataset.corpus_path, [row])
    write_jsonl(dataset.queries_path, [{"id": "q", "query": "first", gold_key: ["a"]}])
    dataset = prep.Dataset(suite, dataset.corpus_path, dataset.queries_path)

    with prep.prepared_benchmark(dataset) as result:
        original_name = result.collection_name
    stored = backend.collections[original_name]["records"]["a"]
    assert stored.content == content.strip()

    row[content_key] = content + "changed tail"
    write_jsonl(dataset.corpus_path, [row])
    with prep.prepared_benchmark(dataset) as result:
        assert result.collection_name != original_name
        stored = backend.collections[result.collection_name]["records"]["a"]
        assert stored.content == row[content_key]
    assert original_name in backend.collections
    assert backend.deleted == []


def test_partial_collection_seeds_only_missing(dataset, backend):
    with prep.prepared_benchmark(dataset) as result:
        name = result.collection_name
    del backend.collections[name]["records"]["b"]
    backend.seeded.clear()
    with prep.prepared_benchmark(dataset):
        pass
    assert backend.seeded == ["b"]


def test_incomplete_seed_aborts_and_closes(dataset, backend):
    backend.omit = True
    with pytest.raises(prep.PreparationError, match="incomplete"):
        with prep.prepared_benchmark(dataset):
            pytest.fail("must not evaluate")
    assert backend.stores[-1].closed


@pytest.mark.parametrize("failure", ["fail_probe", "fail_sparse"])
def test_rebuild_validates_dependencies_before_delete(dataset, backend, failure):
    with prep.prepared_benchmark(dataset):
        pass
    setattr(backend, failure, True)
    with pytest.raises((RuntimeError, ImportError)):
        with prep.prepared_benchmark(dataset, rebuild=True, assume_yes=True):
            pytest.fail("must not evaluate")
    assert backend.deleted == []
    assert backend.stores[-1].closed


def test_rebuild_deletes_only_current_fingerprint(
    dataset, backend, monkeypatch, capsys
):
    with prep.prepared_benchmark(dataset) as result:
        old_name = result.collection_name
    monkeypatch.setenv("VECTOR_EMBEDDING_MODEL", "other-model")
    with prep.prepared_benchmark(dataset) as result:
        name = result.collection_name
    backend.seeded.clear()
    monkeypatch.setattr(prep.sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(
        "builtins.input", lambda _: pytest.fail("--yes must not prompt")
    )
    with prep.prepared_benchmark(dataset, rebuild=True, assume_yes=True):
        pass
    assert backend.deleted == [name]
    assert old_name in backend.collections
    assert backend.seeded == ["a", "b"]
    assert (
        f"[WARNING] Rebuilding dedicated benchmark collection: {name}"
        in capsys.readouterr().out
    )


@pytest.mark.parametrize("answer", ["", "n", "unexpected", "y", " YES "])
def test_rebuild_requires_affirmative_confirmation(
    dataset, backend, monkeypatch, answer
):
    with prep.prepared_benchmark(dataset) as result:
        name = result.collection_name
    original = backend.collections[name]
    backend.seeded.clear()
    monkeypatch.setattr(prep.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: answer)

    if answer.strip().lower() in {"y", "yes"}:
        with prep.prepared_benchmark(dataset, rebuild=True):
            pass
        assert backend.deleted == [name]
        assert backend.seeded == ["a", "b"]
    else:
        with pytest.raises(prep.PreparationError, match="cancelled"):
            with prep.prepared_benchmark(dataset, rebuild=True):
                pytest.fail("refusal must prevent evaluation")
        assert backend.deleted == []
        assert backend.seeded == []
        assert backend.collections[name] is original
    assert backend.stores[-1].closed


def test_non_tty_rebuild_refuses_deletion_and_identifies_target(
    dataset, backend, monkeypatch, capsys
):
    monkeypatch.setenv(
        "QDRANT_BASE_URL",
        "https://user:password@qdrant:6333/proxy/path-secret?token=secret",
    )
    with prep.prepared_benchmark(dataset) as result:
        name = result.collection_name
    original = backend.collections[name]
    backend.seeded.clear()
    monkeypatch.setattr(prep.sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(
        "builtins.input", lambda _: pytest.fail("non-TTY must not prompt")
    )
    with pytest.raises(prep.PreparationError, match="--rebuild --yes"):
        with prep.prepared_benchmark(dataset, rebuild=True):
            pytest.fail("non-TTY must not delete without --yes")
    assert backend.deleted == []
    assert backend.seeded == []
    assert backend.collections[name] is original
    assert backend.stores[-1].closed
    output = capsys.readouterr().out
    assert name in output
    assert "Qdrant: https://qdrant:6333" in output
    assert "Existing corpus records: 2" in output
    assert all(
        secret not in output for secret in ("user", "password", "token", "secret")
    )


@pytest.mark.parametrize("interruption", [EOFError, KeyboardInterrupt])
def test_interrupted_confirmation_preserves_collection_and_releases_lock(
    dataset, backend, monkeypatch, interruption
):
    with prep.prepared_benchmark(dataset) as result:
        name = result.collection_name
    original = backend.collections[name]
    backend.seeded.clear()
    monkeypatch.setattr(prep.sys.stdin, "isatty", lambda: True)

    def interrupt(_):
        raise interruption

    monkeypatch.setattr("builtins.input", interrupt)
    expected = prep.PreparationError if interruption is EOFError else KeyboardInterrupt
    with pytest.raises(expected):
        with prep.prepared_benchmark(dataset, rebuild=True):
            pytest.fail("interruption must prevent deletion")
    assert backend.stores[-1].closed
    with prep.prepared_benchmark(dataset):
        pass
    assert backend.collections[name] is original
    assert backend.deleted == []
    assert backend.seeded == []


def test_rebuild_without_existing_collection_does_not_prompt(
    dataset, backend, monkeypatch
):
    monkeypatch.setattr(prep.sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("nothing to delete"))
    with prep.prepared_benchmark(dataset, rebuild=True):
        pass
    assert backend.deleted == []
    assert backend.seeded == ["a", "b"]


@pytest.mark.parametrize(
    ("response", "exit_code"),
    [("non-tty", 1), ("n", 1), (EOFError, 1), (KeyboardInterrupt, 130)],
)
def test_cli_cancelled_rebuild_exits_without_deletion(
    dataset, backend, monkeypatch, response, exit_code
):
    from benchmark import runner

    with prep.prepared_benchmark(dataset) as result:
        name = result.collection_name
    original = backend.collections[name]
    backend.seeded.clear()
    monkeypatch.setattr(runner, "_checkout_root", lambda: dataset.corpus_path.parent)
    monkeypatch.setattr(prep, "ensure_dataset", lambda *_: dataset)
    monkeypatch.setattr(prep.sys.stdin, "isatty", lambda: response != "non-tty")

    def answer(_):
        assert response != "non-tty", "non-TTY input must never be read"
        if isinstance(response, type):
            raise response
        return response

    monkeypatch.setattr("builtins.input", answer)
    assert runner.main(["--suite", "skillret", "--rebuild"]) == exit_code
    assert backend.collections[name] is original
    assert backend.deleted == []
    assert backend.seeded == []
    assert backend.stores[-1].closed


@pytest.mark.parametrize(
    "corruption", ["schema", "modifier", "dimension", "unexpected", "owner"]
)
def test_corrupt_collection_refused(dataset, backend, corruption):
    with prep.prepared_benchmark(dataset) as result:
        name = result.collection_name
    collection = backend.collections[name]
    if corruption == "schema":
        collection["sparse"] = {}
    elif corruption == "modifier":
        collection["sparse"]["sparse"].modifier = None
    elif corruption == "dimension":
        collection["dense"]["dense"].size = 9
    elif corruption == "owner":
        collection["records"]["a"].user_id = "other"
    else:
        collection["records"]["unexpected"] = collection["records"]["a"]
    with pytest.raises(prep.PreparationError):
        with prep.prepared_benchmark(dataset):
            pytest.fail("must not evaluate")


def test_skillreason_instruction_is_explicit_and_env_wins(
    dataset, backend, monkeypatch
):
    write_jsonl(dataset.corpus_path, [{"skill_id": "a", "name": "A", "body": "body"}])
    write_jsonl(
        dataset.queries_path,
        [{"query_id": "q", "query": "question", "positive_ids": ["a"]}],
    )
    dataset = prep.Dataset("skillreason", dataset.corpus_path, dataset.queries_path)
    monkeypatch.delenv("VECTOR_EMBEDDING_QUERY_INSTRUCTION", raising=False)
    with prep.prepared_benchmark(dataset):
        pass
    assert (
        backend.stores[-1].kwargs["query_instruction"]
        == prep.reason.SKILL_REASON_QUERY_INSTRUCTION
    )
    assert "VECTOR_EMBEDDING_QUERY_INSTRUCTION" not in __import__("os").environ
    monkeypatch.setenv("VECTOR_EMBEDDING_QUERY_INSTRUCTION", "")
    with prep.prepared_benchmark(dataset):
        pass
    assert backend.stores[-1].kwargs["query_instruction"] == ""


@pytest.mark.parametrize("suite", ["skillret", "skillreason"])
def test_missing_gold_in_later_query_aborts_before_store(dataset, backend, suite):
    if suite == "skillreason":
        write_jsonl(
            dataset.corpus_path, [{"skill_id": "a", "name": "A", "body": "body"}]
        )
    dataset = prep.Dataset(suite, dataset.corpus_path, dataset.queries_path)
    gold_key = "positive_ids" if suite == "skillreason" else "skill_ids"
    write_jsonl(
        dataset.queries_path,
        [
            {"query_id": "first", "query": "valid sampled query", gold_key: ["a"]},
            {"query_id": "later", "query": "unsampled query", gold_key: ["missing"]},
        ],
    )
    with pytest.raises(
        prep.PreparationError, match="later.*absent from the full corpus"
    ):
        with prep.prepared_benchmark(dataset):
            pytest.fail("missing gold must prevent evaluation")
    assert backend.stores == []
    assert backend.seeded == []
    assert backend.collections == {}


def test_rebuild_missing_gold_preserves_existing_collection(dataset, backend):
    with prep.prepared_benchmark(dataset) as result:
        name = result.collection_name
    collection = backend.collections[name]
    stores_before = len(backend.stores)
    backend.seeded.clear()
    write_jsonl(
        dataset.queries_path,
        [
            {"id": "first", "query": "valid", "skill_ids": ["a"]},
            {"id": "later", "query": "missing gold", "skill_ids": ["missing"]},
        ],
    )
    with pytest.raises(prep.PreparationError, match="absent from the full corpus"):
        with prep.prepared_benchmark(dataset, rebuild=True, assume_yes=True):
            pytest.fail("missing gold must prevent rebuild")
    assert len(backend.stores) == stores_before
    assert backend.collections[name] is collection
    assert set(collection["records"]) == {"a", "b"}
    assert backend.deleted == []
    assert backend.seeded == []


def test_valid_corpus_edit_creates_new_collection_then_reuses(dataset, backend):
    with prep.prepared_benchmark(dataset) as result:
        original_name = result.collection_name
    rows = [json.loads(line) for line in dataset.corpus_path.read_text().splitlines()]
    rows[0]["skill_md"] = "edited document still includes the relevant skill"
    write_jsonl(dataset.corpus_path, rows)
    with prep.prepared_benchmark(dataset) as result:
        edited_name = result.collection_name
    assert edited_name != original_name
    assert original_name in backend.collections
    backend.seeded.clear()
    with prep.prepared_benchmark(dataset) as result:
        assert result.collection_name == edited_name
    assert backend.seeded == []
    assert backend.deleted == []


def test_lock_prevents_concurrent_rebuild():
    with prep._collection_lock("test", "http://qdrant"):
        with pytest.raises(prep.PreparationError, match="in use"):
            with prep._collection_lock("test", "http://qdrant"):
                pass
    with prep._collection_lock("test", "http://qdrant"):
        pass


def test_existing_dataset_does_not_invoke_downloader(tmp_path, monkeypatch):
    base = tmp_path / prep.SKILL_RET_BENCH_PATH
    write_jsonl(
        base / prep.SKILL_RET_CORPUS_JSONL, [{"id": "a", "skill_md": "document"}]
    )
    write_jsonl(
        base / prep.SKILL_RET_QUERIES_JSONL,
        [{"id": "q", "query": "question", "skill_ids": ["a"]}],
    )
    monkeypatch.setattr(
        prep, "install_skill_ret_bench", lambda **kw: pytest.fail("must reuse dataset")
    )
    assert prep.ensure_dataset(tmp_path, "skillret").corpus_path.exists()


def test_missing_dataset_uses_missing_only_installer(tmp_path, monkeypatch):
    calls = []

    def install(**kwargs):
        calls.append(kwargs)
        base = tmp_path / prep.SKILL_RET_BENCH_PATH
        write_jsonl(
            base / prep.SKILL_RET_CORPUS_JSONL, [{"id": "a", "skill_md": "document"}]
        )
        write_jsonl(
            base / prep.SKILL_RET_QUERIES_JSONL,
            [{"id": "q", "query": "question", "skill_ids": ["a"]}],
        )

    monkeypatch.setattr(prep, "install_skill_ret_bench", install)
    prep.ensure_dataset(tmp_path, "skillret")
    assert calls == [{"project_root": tmp_path, "missing_only": True}]


def test_skillreason_missing_checksum_entry_fails(tmp_path, monkeypatch):
    base = tmp_path / "benchmark/skill_reason_bench/data/skillreason-bench/data"
    write_jsonl(base / "skills.jsonl", [{"skill_id": "a", "body": "body"}])
    write_jsonl(
        base / "queries.jsonl",
        [{"query_id": "q", "query": "question", "positive_ids": ["a"]}],
    )
    (base / "stats.json").write_text(
        json.dumps(
            {
                "sha256": {
                    "skills.jsonl": prep.download_data._sha256(base / "skills.jsonl")
                }
            }
        )
    )
    monkeypatch.setattr(
        prep.download_data,
        "download_file",
        lambda *a, **kw: pytest.fail("must not redownload existing files"),
    )
    with pytest.raises(prep.PreparationError, match="checksum"):
        prep.ensure_dataset(tmp_path, "skillreason")


# --- SkillFeed suite -------------------------------------------------------


def make_skillfeed_sample(sample_id, skill_id, body="document body"):
    return {
        "sample_id": sample_id,
        "label_type": "matched",
        "task": {"description": "task text"},
        "ground_truth_skill": {
            "skill_id": skill_id,
            "skill_name": skill_id.title(),
            "skill_description": "description",
            "skill_body_excerpt": body,
            "skill_body_is_full": True,
        },
        "hard_negative_skills": [
            {
                "skill_id": f"{skill_id}-hard",
                "skill_name": "Hard",
                "skill_description": "near miss",
                "skill_body_excerpt": "confusing body",
                "skill_body_is_full": True,
            }
        ],
    }


@pytest.fixture
def skillfeed_dataset(tmp_path, monkeypatch):
    base = tmp_path / prep.SKILLFEED_OUT_DIR
    path = base / prep.SKILLFEED_TEST_JSONL
    write_jsonl(
        path,
        [
            make_skillfeed_sample("s1", "alpha"),
            make_skillfeed_sample("s2", "beta", body="x" * 30_000),
        ],
    )
    monkeypatch.setattr(
        prep,
        "install_skill_feed_bench",
        lambda **kw: pytest.fail("must reuse dataset"),
    )
    return prep.ensure_dataset(tmp_path, "skillfeed")


def test_skillfeed_reuses_installed_eval_file(skillfeed_dataset):
    assert skillfeed_dataset.corpus_path == skillfeed_dataset.queries_path


def test_skillfeed_corpus_is_deduplicated_and_id_namespaced(skillfeed_dataset):
    records = list(prep._records(skillfeed_dataset))
    ids = [record.id for record in records]
    assert ids == [
        "skillfeed:alpha",
        "skillfeed:alpha-hard",
        "skillfeed:beta",
        "skillfeed:beta-hard",
    ]


def test_skillfeed_seeds_full_bodies_under_shared_budget(
    skillfeed_dataset, config, monkeypatch
):
    monkeypatch.setenv("VECTOR_EMBEDDING_MAX_TOKENS", "40000")
    records = list(prep._records(skillfeed_dataset))
    longest = max(len(record.content) for record in records)
    assert longest == 30_000
    assert prep._document_config()["max_tokens"] == 40000


def test_skillfeed_blank_gold_id_aborts_before_store(skillfeed_dataset, backend):
    path = skillfeed_dataset.corpus_path
    broken = make_skillfeed_sample("s2", "beta")
    broken["ground_truth_skill"]["skill_id"] = "  "
    write_jsonl(path, [make_skillfeed_sample("s1", "alpha"), broken])
    dataset = prep.Dataset("skillfeed", path, path)
    with pytest.raises(prep.PreparationError, match="s2.*no gold skill"):
        with prep.prepared_benchmark(dataset):
            pytest.fail("blank gold id must prevent evaluation")
    assert backend.stores == []


def test_skillfeed_prepared_flow_seeds_unique_corpus(skillfeed_dataset, backend):
    with prep.prepared_benchmark(skillfeed_dataset, mode="hybrid") as prepared:
        assert prepared.corpus_size == 4
        assert prepared.memflow.hybrid_search is True
    assert sorted(backend.seeded) == [
        "skillfeed:alpha",
        "skillfeed:alpha-hard",
        "skillfeed:beta",
        "skillfeed:beta-hard",
    ]
    assert backend.stores[-1].kwargs["strict_embedding"] is True


def test_skillfeed_corpus_mode_narrows_records_and_identity(skillfeed_dataset, config):
    gt = dataclasses.replace(skillfeed_dataset, corpus_mode="gt")
    assert [record.id for record in prep._records(gt)] == [
        "skillfeed:alpha",
        "skillfeed:beta",
    ]
    full_fingerprint, _ = prep._fingerprint(skillfeed_dataset, config)
    gt_fingerprint, _ = prep._fingerprint(gt, config)
    assert gt_fingerprint != full_fingerprint


def test_read_only_benchmark_requires_seeded_collection(skillfeed_dataset, backend):
    with pytest.raises(prep.PreparationError, match="does not exist; seed it first"):
        with prep.prepared_benchmark(skillfeed_dataset, seed=False):
            pytest.fail("an absent collection must not reach evaluation")


def test_read_only_benchmark_reuses_and_never_seeds(skillfeed_dataset, backend):
    with prep.prepared_benchmark(skillfeed_dataset, mode="hybrid"):
        pass
    seeded = len(backend.seeded)
    with prep.prepared_benchmark(
        skillfeed_dataset, mode="hybrid", seed=False
    ) as prepared:
        assert prepared.corpus_size == 4
    assert len(backend.seeded) == seeded


def test_skillfeed_runner_aborts_on_unusable_queries(tmp_path, monkeypatch):
    from benchmark import runner

    base = tmp_path / prep.SKILLFEED_OUT_DIR
    path = base / prep.SKILLFEED_TEST_JSONL
    write_jsonl(path, [make_skillfeed_sample("s1", "alpha")])
    monkeypatch.setattr(
        prep,
        "install_skill_feed_bench",
        lambda **kw: pytest.fail("must reuse dataset"),
    )
    dataset = prep.ensure_dataset(tmp_path, "skillfeed")
    # Duplicate sample_id values must fail query validation before any store.
    write_jsonl(
        path,
        [make_skillfeed_sample("s1", "alpha"), make_skillfeed_sample("s1", "beta")],
    )
    dataset = prep.Dataset("skillfeed", path, path)
    with pytest.raises(runner.BenchmarkError, match="duplicate sample_id"):
        runner._load_queries(dataset, None, 42)
