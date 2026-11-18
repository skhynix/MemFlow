# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Prepare complete benchmark corpora in isolated, reusable Qdrant collections."""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import math
import os
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlsplit, urlunsplit

from benchmark.install_benchmark import (
    SKILL_RET_BENCH_PATH,
    SKILL_RET_CORPUS_JSONL,
    SKILL_RET_QUERIES_JSONL,
    SKILLFEED_OUT_DIR,
    SKILLFEED_TEST_JSONL,
    install_skill_feed_bench,
    install_skill_ret_bench,
)
from benchmark.skill_feed_bench import adapter as feed
from benchmark.skill_reason_bench import adapter as reason
from benchmark.skill_reason_bench import download_data
from benchmark.skill_ret_bench import adapter as ret
from memflow import MemFlow, SkillRecord
from memflow.embedding_limits import DEFAULT_EMBEDDING_MAX_TOKENS
from memflow.models import skill_search_text
from memflow.store import (
    DENSE_VECTOR_NAME,
    SPARSE_MODEL_DEFAULT,
    SPARSE_VECTOR_NAME,
    QdrantStore,
)

USER_ID = "benchmark"


class PreparationError(RuntimeError):
    """A preparation failure safe to display without service credentials."""


@dataclass(frozen=True)
class Dataset:
    suite: str
    corpus_path: Path
    queries_path: Path
    # SkillFeed only: which skills the eval file contributes to the corpus.
    # The mode is not part of the document config; each mode yields a
    # distinct record set, and the content digest separates their
    # collection identities.
    corpus_mode: str = feed.DEFAULT_CORPUS_MODE


@dataclass
class PreparedBenchmark:
    memflow: MemFlow
    collection_name: str
    corpus_size: int
    fingerprint: str


def _jsonl(path: Path) -> Iterator[dict[str, Any]]:
    count = 0
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            if line.startswith("version https://git-lfs.github.com/spec/"):
                raise PreparationError(f"Unresolved Git LFS pointer: {path}")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise PreparationError(f"Invalid JSONL at {path}:{number}") from exc
            if not isinstance(row, dict):
                raise PreparationError(f"Expected a JSON object at {path}:{number}")
            count += 1
            yield row
    if not count:
        raise PreparationError(f"Empty dataset file: {path}")


def ensure_dataset(root: Path, suite: str) -> Dataset:
    """Download missing files only, then reject invalid or corrupt local inputs."""
    if suite == "skillret":
        base = root / SKILL_RET_BENCH_PATH
        dataset = Dataset(
            suite, base / SKILL_RET_CORPUS_JSONL, base / SKILL_RET_QUERIES_JSONL
        )
        if not dataset.corpus_path.exists() or not dataset.queries_path.exists():
            install_skill_ret_bench(project_root=root, missing_only=True)
    elif suite == "skillreason":
        base = root / "benchmark/skill_reason_bench/data/skillreason-bench"
        for name in download_data.META_FILES + download_data.DATA_FILES:
            if not (base / name).exists():
                download_data.download_file(name, base, force=False)
        dataset = Dataset(
            suite, base / "data/skills.jsonl", base / "data/queries.jsonl"
        )
        try:
            # Require both entries: a checksum map for just one file is insufficient.
            for path in (dataset.corpus_path, dataset.queries_path):
                download_data.verify_data_file_checksum(path)
        except (SystemExit, ValueError) as exc:
            raise PreparationError(
                "SkillReason checksum validation failed; repair the dataset before running."
            ) from exc
    elif suite == "skillfeed":
        # The eval file embeds every corpus skill, so one file is both corpus
        # and query bank.
        base = root / SKILLFEED_OUT_DIR
        dataset = Dataset(
            suite, base / SKILLFEED_TEST_JSONL, base / SKILLFEED_TEST_JSONL
        )
        if not dataset.corpus_path.exists():
            install_skill_feed_bench()
        if not dataset.corpus_path.exists():
            raise PreparationError(
                "SkillFeed test.jsonl could not be installed; run "
                "`uv run benchmark/install_benchmark.py skill_feed_bench`."
            )
    else:
        raise PreparationError(f"Unsupported benchmark suite: {suite}")
    if suite != "skillfeed":
        _validate_queries(dataset)
    return dataset


def _skillfeed_corpus(
    corpus_path: Path, corpus_mode: str
) -> dict[str, tuple[feed.SkillFeedRecord, bool]]:
    try:
        samples = list(feed.iter_skillfeed_samples(corpus_path))
    except (ValueError, json.JSONDecodeError) as exc:
        raise PreparationError(
            f"Invalid SkillFeed eval file {corpus_path}: {exc}"
        ) from exc
    if not samples:
        raise PreparationError(f"Empty SkillFeed eval file: {corpus_path}")
    return feed.collect_corpus_skills(samples, corpus_mode=corpus_mode)


def _skillfeed_records(corpus_path: Path, corpus_mode: str) -> list[SkillRecord]:
    """Deterministic corpus records in harness order (first occurrence wins).

    Bodies are embedded whole; the shared ``VECTOR_EMBEDDING_MAX_TOKENS``
    budget applies inside the SDK exactly as in the other suites.
    """
    records: list[SkillRecord] = []
    for record, _body_is_full in _skillfeed_corpus(corpus_path, corpus_mode).values():
        skill = feed.skillfeed_record_to_skill(record, USER_ID)
        if not skill.content.strip():
            raise PreparationError(f"Corpus record {skill.id!r} has no content.")
        records.append(QdrantStore._sanitize_content(skill))
    return records


def _validate_queries(dataset: Dataset, corpus_ids: set[str] | None = None) -> None:
    """Check the entire query bank, even when evaluation samples its queries."""
    seen: set[str] = set()
    for row in _jsonl(dataset.queries_path):
        query_id = row.get("query_id", row.get("id"))
        gold = (
            row.get("positive_ids")
            if dataset.suite == "skillreason"
            else row.get("skill_ids", row.get("relevant_skill_ids"))
        )
        if not isinstance(query_id, str) or not query_id.strip() or query_id in seen:
            raise PreparationError("Query IDs must be nonempty and unique.")
        if not isinstance(row.get("query"), str) or not row["query"].strip():
            raise PreparationError(f"Query {query_id!r} has no query text.")
        if (
            not isinstance(gold, list)
            or not gold
            or any(not isinstance(x, str) or not x.strip() for x in gold)
        ):
            raise PreparationError(
                f"Query {query_id!r} has no valid relevant skill IDs."
            )
        if corpus_ids is not None and set(gold) - corpus_ids:
            raise PreparationError(
                f"Query {query_id!r} references relevant skills absent from the full corpus. "
                "Restore matching full corpus and query files before running."
            )
        seen.add(query_id)


def _positive_env(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError as exc:
        raise PreparationError(f"{name} must be a positive integer.") from exc
    if value <= 0:
        raise PreparationError(f"{name} must be a positive integer.")
    return value


def _endpoint_identity(value: str) -> str:
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise PreparationError("Service endpoints must be HTTP(S) URLs.")
    host = parsed.hostname
    if ":" in host:
        host = f"[{host}]"
    if parsed.port:
        host += f":{parsed.port}"
    return urlunsplit((parsed.scheme, host, parsed.path.rstrip("/"), "", ""))


def _document_config() -> dict[str, Any]:
    """Only settings that affect stored document vectors or collection schema."""
    endpoint = os.getenv("VECTOR_EMBEDDING_API_BASE", "")
    if not endpoint:
        raise PreparationError(
            "Set VECTOR_EMBEDDING_API_BASE before running the benchmark."
        )
    distance = os.getenv("QDRANT_DISTANCE", "Cosine")
    index = os.getenv("QDRANT_INDEX_TYPE", "hnsw")
    if distance not in {"Cosine", "Dot", "Euclid"} or index not in {"hnsw", "flat"}:
        raise PreparationError(
            "Use QDRANT_DISTANCE=Cosine/Dot/Euclid and QDRANT_INDEX_TYPE=hnsw/flat."
        )
    max_tokens = DEFAULT_EMBEDDING_MAX_TOKENS
    if os.getenv("VECTOR_EMBEDDING_MAX_TOKENS"):
        max_tokens = _positive_env("VECTOR_EMBEDDING_MAX_TOKENS", max_tokens)
    return {
        "schema_version": 1,
        "embedding_model": os.getenv(
            "VECTOR_EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-4B"
        ),
        "embedding_endpoint": _endpoint_identity(endpoint),
        "dimensions": _positive_env("VECTOR_EMBEDDING_DIMENSIONS", 2560),
        "max_tokens": max_tokens,
        "embedding_strategy": "sdk-prefix-v1",
        "dense_name": DENSE_VECTOR_NAME,
        "distance": distance,
        "sparse_name": SPARSE_VECTOR_NAME,
        "sparse_model": os.getenv("QDRANT_SPARSE_MODEL", SPARSE_MODEL_DEFAULT),
        "sparse_modifier": "idf",
        "index": index,
        "hnsw_m": _positive_env("QDRANT_INDEX_M", 16) if index == "hnsw" else 0,
        "hnsw_ef_construct": _positive_env("QDRANT_INDEX_EF_CONSTRUCT", 100),
    }


def _validate_skillfeed_gold(dataset: Dataset, corpus_ids: set[str]) -> None:
    """Every sample's gold skill must exist in the reconstructed corpus."""
    for number, sample in enumerate(
        feed.iter_skillfeed_samples(dataset.queries_path), 1
    ):
        gold = sample.get("ground_truth_skill") or {}
        raw_id = str(gold.get("skill_id", "")).strip()
        sample_id = str(sample.get("sample_id", number))
        if not raw_id:
            raise PreparationError(f"SkillFeed sample {sample_id} has no gold skill.")
        if feed.skillfeed_skill_id(raw_id) not in corpus_ids:
            raise PreparationError(
                f"SkillFeed sample {sample_id} references a gold skill absent "
                "from the reconstructed corpus; reinstall test.jsonl."
            )


def _records(dataset: Dataset) -> Iterator[SkillRecord]:
    if dataset.suite == "skillfeed":
        yield from _skillfeed_records(dataset.corpus_path, dataset.corpus_mode)
        return
    for raw in _jsonl(dataset.corpus_path):
        key = "id" if dataset.suite == "skillret" else "skill_id"
        if not isinstance(raw.get(key), str) or not raw[key].strip():
            raise PreparationError("Corpus IDs must be nonempty strings.")
        if dataset.suite == "skillret":
            record = ret.normalize_skill_ret_record(raw)
            skill = ret.skill_ret_record_to_skill(record, USER_ID)
        else:
            record = reason.normalize_skill_reason_record(raw)
            skill = reason.skill_reason_record_to_skill(record, USER_ID)
        if not skill.content.strip():
            raise PreparationError(f"Corpus record {skill.id!r} has no content.")
        yield QdrantStore._sanitize_content(skill)


def _fingerprint(dataset: Dataset, config: dict[str, Any]) -> tuple[str, set[str]]:
    digest = hashlib.sha256()
    digest.update(
        json.dumps({"suite": dataset.suite, "config": config}, sort_keys=True).encode()
    )
    # Sorting small per-record digests makes harmless corpus reordering reusable.
    records: dict[str, str] = {}
    for record in _records(dataset):
        if record.id in records:
            raise PreparationError(f"Duplicate corpus ID: {record.id}")
        payload = {
            "id": record.id,
            "text": skill_search_text(record),
            "title": record.title,
            "category": record.category,
            "tags": record.tags,
            "metadata": record.metadata,
        }
        records[record.id] = hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
    for key, value in sorted(records.items()):
        digest.update(json.dumps([key, value], ensure_ascii=False).encode())
    return digest.hexdigest(), set(records)


@contextmanager
def _collection_lock(name: str, endpoint: str) -> Iterator[None]:
    identity = hashlib.sha256(f"{endpoint}/{name}".encode()).hexdigest()
    directory = Path(tempfile.gettempdir()) / f"memflow-bench-{os.getuid()}"
    directory.mkdir(mode=0o700, exist_ok=True)
    with (directory / f"{identity}.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise PreparationError(
                f"Collection {name} is in use by another local benchmark."
            ) from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _validate_schema(store: QdrantStore, config: dict[str, Any]) -> None:
    info = store._client.get_collection(store._collection_name)
    vectors = info.config.params.vectors
    sparse = info.config.params.sparse_vectors or {}
    if (
        not isinstance(vectors, dict)
        or set(vectors) != {DENSE_VECTOR_NAME}
        or set(sparse) != {SPARSE_VECTOR_NAME}
    ):
        raise PreparationError(
            "Benchmark collection must contain named dense and sparse vectors."
        )
    dense = vectors[DENSE_VECTOR_NAME]
    if dense.size != config["dimensions"] or dense.distance != config["distance"]:
        raise PreparationError(
            "Benchmark collection dense vector configuration does not match."
        )
    if sparse[SPARSE_VECTOR_NAME].modifier != "idf":
        raise PreparationError(
            "Benchmark collection sparse vectors require the IDF modifier."
        )
    hnsw = info.config.hnsw_config
    if hnsw.m != config["hnsw_m"] or hnsw.ef_construct != config["hnsw_ef_construct"]:
        raise PreparationError(
            "Benchmark collection index configuration does not match."
        )


def _existing_ids(store: QdrantStore, expected: set[str]) -> set[str]:
    ids = store.list_ids()
    actual = set(ids)
    if len(ids) != len(actual) or store.count() != len(ids) or actual - expected:
        raise PreparationError(
            "Benchmark collection contains duplicate, invalid, or unexpected IDs."
        )
    if set(store.list_ids(user_id=USER_ID)) != actual:
        raise PreparationError(
            "Benchmark collection contains records owned by a different user."
        )
    return actual


def _create_collection(store: QdrantStore, config: dict[str, Any]) -> None:
    from qdrant_client import models

    store._client.create_collection(
        collection_name=store._collection_name,
        vectors_config={
            DENSE_VECTOR_NAME: models.VectorParams(
                size=config["dimensions"], distance=config["distance"]
            )
        },
        sparse_vectors_config={
            SPARSE_VECTOR_NAME: models.SparseVectorParams(
                index=models.SparseIndexParams(), modifier=models.Modifier.IDF
            )
        },
        hnsw_config=models.HnswConfigDiff(
            m=config["hnsw_m"], ef_construct=config["hnsw_ef_construct"]
        ),
    )
    for name in ("user_id", "kind"):
        store._client.create_payload_index(
            collection_name=store._collection_name,
            field_name=name,
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
    store._named_schema = True
    store._sparse_enabled = True


async def _seed_missing(
    store: QdrantStore, dataset: Dataset, missing: set[str]
) -> None:
    batch: list[SkillRecord] = []
    for record in _records(dataset):
        if record.id in missing:
            batch.append(record)
        if len(batch) == 100:
            await store.add_async(batch, batch_size=10, max_workers=10)
            batch = []
    if batch:
        await store.add_async(batch, batch_size=10, max_workers=10)


def _confirm_rebuild(
    name: str, endpoint: str, record_count: int, *, assume_yes: bool
) -> None:
    destination = urlsplit(endpoint)
    # Proxy paths can contain credentials; show only the server origin.
    server = urlunsplit((destination.scheme, destination.netloc, "", "", ""))
    print(
        f"[WARNING] Rebuilding dedicated benchmark collection: {name} (deleting this collection only)\n"
        f"Qdrant: {server}\n"
        f"Existing corpus records: {record_count}",
        flush=True,
    )
    if assume_yes:
        return
    if not sys.stdin.isatty():
        raise PreparationError(
            "Rebuilding an existing collection requires interactive confirmation. "
            "Use --rebuild --yes to explicitly allow deletion in a script."
        )
    try:
        answer = input("Delete this collection and re-embed its corpus? [y/N] ")
    except EOFError:
        raise PreparationError(
            "Rebuild cancelled; the collection was not deleted."
        ) from None
    if answer.strip().lower() not in {"y", "yes"}:
        raise PreparationError("Rebuild cancelled; the collection was not deleted.")


@contextmanager
def prepared_benchmark(
    dataset: Dataset,
    *,
    mode: str | None = None,
    rebuild: bool = False,
    assume_yes: bool = False,
    seed: bool = True,
) -> Iterator[PreparedBenchmark]:
    """Hold a local collection lock through evaluation and always close the client.

    ``seed=False`` makes the context read-only: identity, schema, and
    ownership still validate, but an incomplete corpus raises instead of
    paying for embeddings — for harnesses that only evaluate.
    """
    if mode not in {None, "dense", "hybrid"}:
        raise PreparationError("Search mode must be dense or hybrid.")
    config = _document_config()
    fingerprint, expected = _fingerprint(dataset, config)
    if dataset.suite == "skillfeed":
        _validate_skillfeed_gold(dataset, expected)
    else:
        _validate_queries(dataset, expected)
    name = f"memflow_bench_{dataset.suite}_{fingerprint}"
    endpoint = _endpoint_identity(os.getenv("QDRANT_BASE_URL", "http://localhost:6333"))
    instruction = os.getenv("VECTOR_EMBEDDING_QUERY_INSTRUCTION")
    if instruction is None and dataset.suite == "skillreason":
        instruction = reason.SKILL_REASON_QUERY_INSTRUCTION
    with _collection_lock(name, endpoint):
        store = QdrantStore(
            collection_name=name,
            provision=False,
            create_with_sparse=True,
            strict_embedding=True,
            query_instruction=instruction,
        )
        try:
            # Validate SDK configuration, dependencies and both services before deletion.
            memory = MemFlow(
                store=store,
                use_env=False,
                hybrid_search=None if mode is None else mode == "hybrid",
            )
            store._get_sparse_model()
            probe = store._compute_emb("benchmark service availability", is_query=True)
            if len(probe) != config["dimensions"] or not all(
                math.isfinite(x) for x in probe
            ):
                raise PreparationError(
                    "Embedding endpoint returned an invalid vector or dimension."
                )
            exists = store._client.collection_exists(name)
            if not exists and not seed:
                raise PreparationError(
                    f"Collection {name} does not exist; seed it first "
                    "(run_seeding.py or memflow-bench --suite skillfeed) "
                    "before evaluating."
                )
            if exists:
                _validate_schema(store, config)
                existing = _existing_ids(store, expected)
            else:
                existing = set()
            if rebuild and exists:
                _confirm_rebuild(name, endpoint, len(existing), assume_yes=assume_yes)
                store._client.delete_collection(name)
                exists = False
                existing = set()
            if not exists:
                _create_collection(store, config)
                _validate_schema(store, config)
            missing = expected - existing
            print(
                f"Collection {name}: {len(existing)}/{len(expected)} corpus records ready; {len(missing)} to seed.",
                flush=True,
            )
            if missing and not seed:
                raise PreparationError(
                    f"Collection {name} is missing {len(missing)} corpus "
                    "records; seed it first (run_seeding.py or "
                    "memflow-bench --suite skillfeed) before evaluating."
                )
            if missing:
                asyncio.run(_seed_missing(store, dataset, missing))
            if _existing_ids(store, expected) != expected:
                raise PreparationError(
                    "Benchmark corpus remains incomplete; evaluation was not started. Rerun to seed missing records."
                )
            yield PreparedBenchmark(memory, name, len(expected), fingerprint)
        finally:
            store._client.close()
