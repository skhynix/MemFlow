# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""SkillFeed Benchmark for MemFlow (personalized skill routing, dense vs rerank).

Data flow (all steps deterministic, no LLM):

1. ``run_seeding.py`` seeds the corpus reconstructed from ``test.jsonl``
   through ``benchmark.preparation.prepared_benchmark`` (shared collection,
   bodies embedded whole under ``VECTOR_EMBEDDING_MAX_TOKENS``).
2. ``run_retrieval.py`` runs the dense/dense+rerank matrix through
   ``MemFlowSkillFeedAdapter`` and scores it with
   ``evaluate_skillfeed_queries`` (IR metrics + hard-negative penetration +
   label stratification), then ``build_flip_report`` compares the reranked
   run against its dense baseline.
"""

from .adapter import (
    CORPUS_MODES,
    MemFlowSkillFeedAdapter,
    SkillFeedQuery,
    SkillFeedRecord,
    collect_corpus_skills,
    iter_skillfeed_samples,
    load_skillfeed_queries,
    normalize_skillfeed_query,
    normalize_skillfeed_skill,
    query_text_from_task,
    skillfeed_record_to_skill,
)
from .evaluation import (
    SkillFeedEvaluationResult,
    aggregate_hard_negative_metrics,
    aggregate_query_metrics,
    build_flip_report,
    compute_binary_ir_metrics,
    compute_hard_negative_metrics,
    evaluate_skillfeed_queries,
)

__all__ = [
    "CORPUS_MODES",
    "MemFlowSkillFeedAdapter",
    "SkillFeedEvaluationResult",
    "SkillFeedQuery",
    "SkillFeedRecord",
    "aggregate_hard_negative_metrics",
    "aggregate_query_metrics",
    "build_flip_report",
    "collect_corpus_skills",
    "compute_binary_ir_metrics",
    "compute_hard_negative_metrics",
    "evaluate_skillfeed_queries",
    "iter_skillfeed_samples",
    "load_skillfeed_queries",
    "normalize_skillfeed_query",
    "normalize_skillfeed_skill",
    "query_text_from_task",
    "skillfeed_record_to_skill",
]
