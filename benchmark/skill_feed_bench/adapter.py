# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Adapter for the SkillFeed benchmark (personalized skill routing).

SkillFeed (HuggingFace ``ggotlogg/SkillFeed``, MIT) ships one JSONL file,
``test.jsonl``: evaluation samples that each carry a task, per-sample user
constraints, the ground-truth skill, and four hard-negative skills — with the
full skill body embedded in every skill entry (``skill_body_is_full``). The
benchmark corpus is therefore reconstructed from the eval file itself; the
separate 2.9 GB ``skills_indexed_full.jsonl`` is not needed.

Conversion is deterministic (no LLM, no randomness): skills are namespaced
``skillfeed:<dataset skill_id>`` and queries are the task description. The
per-sample ``user_context_constraints`` are carried on each query unchanged;
turning them into retrieved context is a separate stage (follow-up MR).

Retrieval goes through ``MemFlow.search`` one query at a time — batch/list
queries bypass the reranker, which is one of the two stages under evaluation.
The store filter (``user_id``) stays on the corpus user for every condition.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from memflow import MemFlow, SkillRecord

SKILLFEED_CORPUS_SOURCE = "https://huggingface.co/datasets/ggotlogg/SkillFeed"
SKILLFEED_ID_PREFIX = "skillfeed:"

#: Corpus construction modes (see ``collect_corpus_skills``).
CORPUS_MODES = ("gt+hardneg", "gt")
DEFAULT_CORPUS_MODE = "gt+hardneg"

# Rough chars-per-token ratio for the char-based token estimate used when
# truncating long skill bodies before seeding (mirrors skill_ret_bench;
# err low so the truncation point stays under the embedding server window).
_CHARS_PER_TOKEN = 3.5

_LABEL_TYPES = ("matched", "persona_counterfactual")


def skillfeed_skill_id(raw_skill_id: Any) -> str:
    """Namespace a dataset skill ID for storage and gold joins.

    The dataset's ``skill_id`` is a stable ASCII slug; ``skill_name`` is not
    (a handful are non-Latin display names), and the two differ for ~2% of
    skills, so the ID — not the name — is the corpus key.
    """
    return f"{SKILLFEED_ID_PREFIX}{str(raw_skill_id).strip()}"


@dataclass
class SkillFeedRecord:
    """A single skill reconstructed from the SkillFeed eval file."""

    id: str
    title: str
    content: str
    category: str = "general"
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SkillFeedQuery:
    """One evaluation query: the sample's task against its gold skill(s)."""

    sample_id: str
    query: str
    relevant_skill_ids: list[str]
    hard_negative_skill_ids: list[str]
    label_type: str = ""
    split_group_id: str = ""
    category: str = "unknown"
    constraints: dict[str, Any] = field(default_factory=dict)


@dataclass
class SkillFeedCorpusStats:
    """Statistics for corpus reconstruction and seeding."""

    source: str
    test_jsonl_path: str
    corpus_mode: str
    num_samples: int = 0
    num_skill_mentions: int = 0
    num_deduplicated: int = 0
    num_partial_bodies: int = 0
    num_records: int = 0
    num_seeded: int = 0
    num_reused: int = 0
    num_skipped: int = 0
    num_seed_skipped: int = 0
    num_deleted: int = 0
    num_truncated: int = 0
    #: Effective truncation ceiling applied to seeded bodies. Recorded
    #: because it changes what was embedded (the published run used a
    #: non-default 8000) and results JSONs are meant to be self-describing.
    max_text_tokens: int = 0
    category_counts: dict[str, int] = field(default_factory=dict)

    @property
    def active_corpus_size(self) -> int:
        return self.num_seeded + self.num_reused

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["active_corpus_size"] = self.active_corpus_size
        return payload


def iter_jsonl_records(path: str | Path) -> Iterator[dict[str, Any]]:
    """Stream a JSONL file as dictionaries."""
    jsonl_path = Path(path)
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {jsonl_path}:{line_number}: {exc.msg}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected object at {jsonl_path}:{line_number}, "
                    f"got {type(record).__name__}"
                )
            yield record


def iter_skillfeed_samples(path: str | Path) -> Iterator[dict[str, Any]]:
    """Iterate SkillFeed evaluation samples (raw dicts, file order)."""
    for raw in iter_jsonl_records(path):
        if "task" not in raw or "ground_truth_skill" not in raw:
            raise ValueError(
                "Not a SkillFeed sample (missing 'task' or "
                f"'ground_truth_skill'): keys={sorted(raw)[:8]}"
            )
        yield raw


def _clean_text(value: Any) -> str:
    return " ".join(str(value).split()) if value is not None else ""


def normalize_skillfeed_skill(raw: dict[str, Any]) -> SkillFeedRecord:
    """Normalize one embedded skill entry (ground truth or hard negative).

    Expected schema (per-sample skill objects):
    - skill_id, skill_name, skill_category, skill_description
    - skill_body_excerpt, skill_body_is_full, skill_body_length, folder
    """
    raw_id = str(raw.get("skill_id", "")).strip()
    category = _clean_text(raw.get("skill_category")) or "general"
    description = _clean_text(raw.get("skill_description"))
    # ``skill_body_excerpt`` carries the whole body when skill_body_is_full
    # is true (verified on the dataset); fall back to the description so an
    # empty body still embeds something rather than embedding nothing.
    body = str(raw.get("skill_body_excerpt") or "").strip() or description
    is_full = raw.get("skill_body_is_full") is True

    metadata: dict[str, Any] = {
        "name": str(raw.get("skill_name", "")).strip(),
        "description": description,
        "skill_id": raw_id,
        "folder": _clean_text(raw.get("folder")),
        "body_is_full": is_full,
    }
    metadata = {k: v for k, v in metadata.items() if v not in ("", None)}

    return SkillFeedRecord(
        id=skillfeed_skill_id(raw_id) if raw_id else "",
        title=metadata.get("name") or raw_id,
        content=body,
        category=category,
        tags=[category] if category != "general" else [],
        metadata=metadata,
    )


def _sample_skills(sample: dict[str, Any], *, include_hard_negatives: bool):
    """Yield (kind, raw skill) pairs in deterministic file order."""
    yield "ground_truth", sample["ground_truth_skill"]
    if include_hard_negatives:
        for raw in sample.get("hard_negative_skills") or []:
            yield "hard_negative", raw


def collect_corpus_skills(
    samples: Iterable[dict[str, Any]],
    corpus_mode: str = DEFAULT_CORPUS_MODE,
) -> dict[str, tuple[SkillFeedRecord, bool]]:
    """Reconstruct the corpus from eval samples, deduplicated by skill ID.

    ``gt+hardneg`` (default) includes every hard negative so retrieval must
    discriminate the persona-matched skill from engineered near-misses;
    ``gt`` keeps only ground-truth skills (a corpus this small makes the task
    trivially easy — use it only for smoke tests). First occurrence wins on
    duplicates (a skill is gold for one sample and a hard negative for
    another).

    Returns an ordered mapping ``record.id -> (record, body_is_full)``.
    """
    if corpus_mode not in CORPUS_MODES:
        raise ValueError(
            f"corpus_mode must be one of {CORPUS_MODES}, got {corpus_mode!r}"
        )
    include_hard = corpus_mode == "gt+hardneg"
    corpus: dict[str, tuple[SkillFeedRecord, bool]] = {}
    for sample in samples:
        for _, raw in _sample_skills(sample, include_hard_negatives=include_hard):
            record = normalize_skillfeed_skill(raw)
            if not record.id or record.id in corpus:
                continue
            corpus[record.id] = (record, raw.get("skill_body_is_full") is True)
    return corpus


def skillfeed_record_to_skill(record: SkillFeedRecord, user_id: str) -> SkillRecord:
    """Convert a SkillFeed corpus record into a MemFlow SkillRecord.

    Metadata goes under ``metadata['skill']`` so ``skill_search_text`` picks
    up the name and description alongside the body, mirroring skill_ret_bench.
    """
    return SkillRecord(
        id=record.id,
        title=record.title,
        content=record.content,
        user_id=user_id,
        category=record.category,
        tags=list(record.tags),
        kind="skill",
        metadata={"skill": dict(record.metadata)},
    )


def normalize_skillfeed_query(sample: dict[str, Any]) -> SkillFeedQuery | None:
    """Turn one eval sample into a query, or ``None`` if it has no usable query.

    Query text is ``task.description``; ``--include-core-requirements`` style
    merging is the caller's choice via ``query_text_from_task`` because the
    description alone is the dataset's own retrieval formulation. Gold stays
    exactly the one ``ground_truth_skill`` (binary qrels by construction).
    """
    sample_id = str(sample.get("sample_id", "")).strip()
    task = sample.get("task") or {}
    description = _clean_text(task.get("description"))
    gold = sample.get("ground_truth_skill") or {}
    gold_id = skillfeed_skill_id(gold.get("skill_id", "")) if gold else ""
    if not sample_id or not description or not gold.get("skill_id"):
        return None
    hard_ids = [
        skillfeed_skill_id(h.get("skill_id", ""))
        for h in sample.get("hard_negative_skills") or []
        if str(h.get("skill_id", "")).strip()
    ]
    return SkillFeedQuery(
        sample_id=sample_id,
        query=description,
        relevant_skill_ids=[gold_id],
        hard_negative_skill_ids=hard_ids,
        label_type=str(sample.get("label_type", "")),
        split_group_id=str(sample.get("split_group_id", "")),
        category=_clean_text(gold.get("skill_category")) or "unknown",
        constraints=dict(sample.get("user_context_constraints") or {}),
    )


def query_text_from_task(task: dict[str, Any], *, include_core_requirements: bool):
    """Compose the query string from the task fields.

    Core requirements are appended as an explicit list so the embedding sees
    the acceptance criteria; off by default because the dataset authors built
    their own retrieval diagnostics on the description alone.
    """
    description = _clean_text(task.get("description"))
    if not include_core_requirements:
        return description
    requirements = [
        _clean_text(item)
        for item in (task.get("core_requirements") or [])
        if _clean_text(item)
    ]
    if not requirements:
        return description
    joined = "; ".join(requirements)
    return f"{description} Requirements: {joined}"


def load_skillfeed_queries(
    path: str | Path,
    *,
    label_filter: str | None = None,
    include_core_requirements: bool = False,
    max_queries: int | None = None,
) -> list[SkillFeedQuery]:
    """Load evaluation queries from ``test.jsonl`` in file order.

    ``label_filter`` narrows to one ``label_type`` (``matched`` or
    ``persona_counterfactual``) — the counterfactual subset is where any
    personalization signal must show up (its twin samples share one query
    text but have different gold skills).
    """
    if label_filter is not None and label_filter not in _LABEL_TYPES:
        raise ValueError(
            f"label_filter must be one of {_LABEL_TYPES}, got {label_filter!r}"
        )
    queries: list[SkillFeedQuery] = []
    for sample in iter_skillfeed_samples(path):
        label = str(sample.get("label_type", ""))
        if label_filter is not None and label != label_filter:
            continue
        query = normalize_skillfeed_query(sample)
        if query is None:
            continue
        if include_core_requirements:
            composed = query_text_from_task(
                sample.get("task") or {}, include_core_requirements=True
            )
            if composed:
                query.query = composed
        queries.append(query)
        if max_queries is not None and len(queries) >= max_queries:
            break
    return queries


def _resolve_max_text_tokens(explicit: int | None) -> int:
    if explicit is not None:
        return explicit
    val = os.getenv("VECTOR_EMBEDDING_MAX_TOKENS")
    if val:
        try:
            return int(val)
        except ValueError:
            pass
    return 8192


def _truncate_record_content(
    record: SkillFeedRecord, max_tokens: int
) -> tuple[SkillFeedRecord, bool]:
    max_chars = int(max_tokens * _CHARS_PER_TOKEN)
    if len(record.content) <= max_chars:
        return record, False
    return replace(record, content=record.content[:max_chars]), True


def _collect_existing_skill_ids(memflow: MemFlow, user_id: str) -> set[str]:
    try:
        return {pid for pid in memflow.store.list_ids(user_id=user_id) if pid}
    except Exception as exc:
        raise RuntimeError(
            "Failed to list existing skills before SkillFeed corpus reuse for "
            f"user_id={user_id!r}; refusing to seed because duplicate corpus "
            "IDs could be created. Resolve the list error before rerunning; "
            "use --clear-existing only for an intentional fresh reseed."
        ) from exc


async def seed_skillfeed_corpus(
    memflow: MemFlow,
    user_id: str,
    test_jsonl_path: str | Path,
    corpus_mode: str = DEFAULT_CORPUS_MODE,
    clear_existing: bool = False,
    batch_size: int = 100,
    max_workers: int = 12,
    use_sync: bool = False,
    max_text_tokens: int | None = None,
) -> SkillFeedCorpusStats:
    """Seed the reconstructed SkillFeed corpus into MemFlow."""
    if corpus_mode not in CORPUS_MODES:
        raise ValueError(
            f"corpus_mode must be one of {CORPUS_MODES}, got {corpus_mode!r}"
        )
    test_jsonl_path = Path(test_jsonl_path)
    if not test_jsonl_path.exists():
        raise FileNotFoundError(f"SkillFeed test.jsonl not found: {test_jsonl_path}")

    stats = SkillFeedCorpusStats(
        source=SKILLFEED_CORPUS_SOURCE,
        test_jsonl_path=str(test_jsonl_path),
        corpus_mode=corpus_mode,
    )
    print("\n=== Seeding SkillFeed Benchmark Corpus ===")

    samples = list(iter_skillfeed_samples(test_jsonl_path))
    stats.num_samples = len(samples)
    include_hard = corpus_mode == "gt+hardneg"

    mentions = [
        raw
        for sample in samples
        for _, raw in _sample_skills(sample, include_hard_negatives=include_hard)
    ]
    stats.num_skill_mentions = len(mentions)
    corpus = collect_corpus_skills(samples, corpus_mode=corpus_mode)
    stats.num_records = len(corpus)
    # Mentions that never became corpus entries: blank IDs (skipped) plus
    # repeats of an already-seen skill (deduplicated).
    blank_ids = sum(1 for raw in mentions if not str(raw.get("skill_id", "")).strip())
    stats.num_skipped += blank_ids
    stats.num_deduplicated = stats.num_skill_mentions - blank_ids - len(corpus)
    stats.num_partial_bodies = sum(1 for _, is_full in corpus.values() if not is_full)

    existing_ids: set[str] = set()
    if clear_existing:
        # Delete scope spans the WHOLE collection, not just this user: Qdrant
        # point identity is derived from the record id alone (no user
        # component) and add is an upsert, so re-seeding corpus ids under a
        # different user_id would silently re-parent the other user's points.
        # Reusing ids across users/collection runs is corruption, not a
        # feature — clear the ids regardless of who owns them now.
        print("Clearing existing SkillFeed skills...")
        existing = _collect_existing_skill_ids(memflow, user_id=None)
        to_delete = sorted(set(corpus) & existing)
        print(f"  Clearing {len(to_delete)} existing skills...")
        stats.num_deleted = memflow.store.delete_many(to_delete)
        print(f"  Deleted {stats.num_deleted} existing skills")
    else:
        existing_ids = _collect_existing_skill_ids(memflow, user_id=user_id)
        print(f"Reusing existing skills by ID ({len(existing_ids)} available)")

    max_tokens = _resolve_max_text_tokens(max_text_tokens)
    stats.max_text_tokens = max_tokens
    print("Converting corpus records...")

    categories: Counter[str] = Counter()
    skills_to_seed: list[SkillRecord] = []
    for record, _body_is_full in corpus.values():
        categories[record.category] += 1
        if not clear_existing and record.id in existing_ids:
            stats.num_reused += 1
            continue
        record, was_truncated = _truncate_record_content(record, max_tokens)
        if was_truncated:
            stats.num_truncated += 1
        skills_to_seed.append(skillfeed_record_to_skill(record, user_id=user_id))

    total = len(skills_to_seed)
    for offset in range(0, total, batch_size):
        batch = skills_to_seed[offset : offset + batch_size]
        result = (
            memflow.add(skill=batch)
            if use_sync
            else await memflow.add_async(skill=batch, max_workers=max_workers)
        )
        stats.num_seeded += result.get("num_seeded", 0)
        # Store-side skips (duplicate ids etc.) are a different failure mode
        # from blank dataset ids; keep the counters separate.
        stats.num_seed_skipped += result.get("num_skipped", 0)
        print(
            f"\r  Seeded {stats.num_seeded}/{total} ({stats.num_reused} reused)",
            end="",
            flush=True,
        )

    stats.category_counts = dict(sorted(categories.items()))
    print()
    print(
        f"Corpus seeding complete: {stats.num_seeded} seeded, "
        f"{stats.num_reused} reused, {stats.num_deduplicated} deduplicated "
        f"({stats.num_skipped} blank ids, {stats.num_seed_skipped} store-skipped, "
        f"{stats.num_truncated} truncated @ {stats.max_text_tokens} tokens)\n"
    )
    return stats


class MemFlowSkillFeedAdapter:
    """Single-string ``MemFlow.search`` wrapper for the SkillFeed A/B matrix.

    Retrieval is per-query by construction: list-batch searches bypass the
    reranker, which is one of the stages under evaluation.
    """

    def __init__(
        self,
        memflow: MemFlow,
        user_id: str,
        corpus_size: int,
        backend: str,
    ) -> None:
        self.memflow = memflow
        self.user_id = user_id
        self.corpus_size = corpus_size
        self.backend = backend

    def get_system_name(self) -> str:
        return "memflow_search_skillfeed"

    def get_system_info(self) -> dict[str, Any]:
        return {
            "method": "memflow.search(single)",
            "backend": self.backend,
            "user_id": self.user_id,
            "corpus_size": self.corpus_size,
        }

    def retrieve(
        self,
        query: str,
        k: int = 5,
        *,
        rerank: bool = True,
    ) -> list[dict[str, Any]]:
        """Retrieve for one query; return ``[{skill_id, title, category, score}]``."""
        search_results = self.memflow.search(
            query,
            user_id=self.user_id,
            top_k=k,
            kind="skill",
            rerank=rerank,
        )
        retrieved: list[dict[str, Any]] = []
        for result in search_results:
            record = result.skill
            score = float(result.score) if result.score is not None else 0.0
            retrieved.append(
                {
                    "skill_id": record.id,
                    "title": record.title,
                    "category": record.category,
                    "score": score,
                }
            )
        return retrieved
