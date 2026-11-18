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
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from memflow import MemFlow, SkillRecord

SKILLFEED_ID_PREFIX = "skillfeed:"

#: Corpus construction modes (see ``collect_corpus_skills``).
CORPUS_MODES = ("gt+hardneg", "gt")
DEFAULT_CORPUS_MODE = "gt+hardneg"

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
