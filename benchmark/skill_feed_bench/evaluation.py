# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Evaluation for the SkillFeed benchmark.

Beyond the standard binary IR metrics (same definitions as skill_ret_bench's
``compute_binary_ir_metrics``), SkillFeed needs three perspective reports the
other harnesses don't:

- **label_type stratification** — the counterfactual subset
  ``persona_counterfactual`` (samples where a different user persona flips
  the gold skill) is where any personalization effect must show up; a rise
  only on ``matched`` samples means the system is adding query noise, not
  personalizing.
- **hard-negative selection rate** — how often an engineered near-miss
  outranks the gold skill within the evaluated cutoff.
- **rank-flip report** — per-sample gold rank change between a baseline run
  and an augmented run (case studies for the MR).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import mean
from typing import Any

from .adapter import (
    MemFlowSkillFeedAdapter,
    SkillFeedQuery,
)


@dataclass
class SkillFeedEvaluationResult:
    """Aggregated and per-query results for one condition run."""

    overall_metrics: dict[str, Any]
    label_stratified_metrics: dict[str, Any]
    hard_negative_metrics: dict[str, Any]
    query_results: list[dict[str, Any]]


def _discount(rank: int) -> float:
    return 1.0 / math.log2(rank + 1)


def _binary_relevance_flags(
    retrieved_ids: Sequence[str], relevant_ids: set[str]
) -> list[int]:
    seen_relevant: set[str] = set()
    flags: list[int] = []
    for skill_id in retrieved_ids:
        if skill_id in relevant_ids and skill_id not in seen_relevant:
            flags.append(1)
            seen_relevant.add(skill_id)
        else:
            flags.append(0)
    return flags


def compute_binary_ir_metrics(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str] | set[str],
    k_values: list[int],
) -> dict[str, Any]:
    """Binary-relevance IR metrics (identical semantics to skill_ret_bench)."""
    relevant_set = {str(skill_id) for skill_id in relevant_ids if str(skill_id)}
    relevance_flags = _binary_relevance_flags(retrieved_ids, relevant_set)
    num_relevant = len(relevant_set)

    hit_at_k: dict[str, float] = {}
    precision_at_k: dict[str, float] = {}
    recall_at_k: dict[str, float] = {}
    f1_at_k: dict[str, float] = {}
    ndcg_at_k: dict[str, float] = {}

    for k in k_values:
        top_flags = relevance_flags[:k]
        rel_in_top_k = sum(top_flags)
        precision = rel_in_top_k / k if k else 0.0
        recall = rel_in_top_k / num_relevant if num_relevant else 0.0
        f1 = (
            (2 * precision * recall / (precision + recall))
            if (precision + recall)
            else 0.0
        )
        dcg = sum(flag * _discount(rank) for rank, flag in enumerate(top_flags, 1))
        ideal_relevant = min(num_relevant, k)
        idcg = sum(_discount(rank) for rank in range(1, ideal_relevant + 1))

        sk = str(k)
        hit_at_k[sk] = 1.0 if rel_in_top_k > 0 else 0.0
        precision_at_k[sk] = precision
        recall_at_k[sk] = recall
        f1_at_k[sk] = f1
        ndcg_at_k[sk] = dcg / idcg if idcg else 0.0

    first_relevant_rank = 0
    precision_sum = 0.0
    running_rel = 0
    for rank, is_relevant in enumerate(relevance_flags, start=1):
        if not is_relevant:
            continue
        running_rel += 1
        precision_sum += running_rel / rank
        if not first_relevant_rank:
            first_relevant_rank = rank

    return {
        "hit_at_k": hit_at_k,
        "precision_at_k": precision_at_k,
        "recall_at_k": recall_at_k,
        "f1_at_k": f1_at_k,
        "ndcg_at_k": ndcg_at_k,
        "reciprocal_rank": 1.0 / first_relevant_rank if first_relevant_rank else 0.0,
        "average_precision": precision_sum / num_relevant if num_relevant else 0.0,
        "num_relevant": num_relevant,
        "num_relevant_retrieved": running_rel,
    }


def _empty_aggregate(k_values: list[int]) -> dict[str, Any]:
    return {
        "num_queries": 0,
        "mrr": 0.0,
        "map": 0.0,
        "hit_at_k": {str(k): 0.0 for k in k_values},
        "precision_at_k": {str(k): 0.0 for k in k_values},
        "recall_at_k": {str(k): 0.0 for k in k_values},
        "f1_at_k": {str(k): 0.0 for k in k_values},
        "ndcg_at_k": {str(k): 0.0 for k in k_values},
    }


def aggregate_query_metrics(
    query_metrics: list[dict[str, Any]], k_values: list[int]
) -> dict[str, Any]:
    if not query_metrics:
        return _empty_aggregate(k_values)
    return {
        "num_queries": len(query_metrics),
        "mrr": mean(m["reciprocal_rank"] for m in query_metrics),
        "map": mean(m["average_precision"] for m in query_metrics),
        **{
            name: {
                str(k): mean(m[name][str(k)] for m in query_metrics) for k in k_values
            }
            for name in (
                "hit_at_k",
                "precision_at_k",
                "recall_at_k",
                "f1_at_k",
                "ndcg_at_k",
            )
        },
    }


def _first_rank(ids: Sequence[str], targets: set[str]) -> int | None:
    """1-based rank of the first entry in ``ids`` that hits ``targets``."""
    for rank, skill_id in enumerate(ids, start=1):
        if skill_id in targets:
            return rank
    return None


def compute_hard_negative_metrics(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
    hard_negative_ids: set[str],
    k_values: list[int],
) -> dict[str, Any]:
    """Per-sample hard-negative penetration within each evaluated cutoff.

    ``selected_at_k``: the sample contributed a hard negative inside top-k
    (false-selection event). ``outranks_gold_at_k``: the best hard negative
    ranks above the best gold hit — strict off-judgement (falls to the
    top-k-boundary rule when gold is outside top-k, so both flags count it).
    ``out_of_coverage`` marks samples whose gold sits beyond max(k_values);
    the aggregate reports the outrank rate overall *and* among in-coverage
    samples (see ``aggregate_hard_negative_metrics``), because a sample
    whose gold never enters the window moves the overall rate purely when
    the near-miss leaves it — an artifact, not improved discrimination.
    """
    effective_k = max(k_values) if k_values else 0
    top = list(retrieved_ids)[:effective_k]
    gold_rank = _first_rank(top, relevant_ids)
    hard_rank = _first_rank(top, hard_negative_ids)
    out_of_coverage = gold_rank is None

    selected_at_k: dict[str, float] = {}
    outranks_gold_at_k: dict[str, float] = {}
    for k in k_values:
        sk = str(k)
        hard_in_k = hard_rank is not None and hard_rank <= k
        # "Selected": a hard negative made top-k at all.
        selected_at_k[sk] = 1.0 if hard_in_k else 0.0
        if hard_rank is None or hard_rank > k:
            outranks_gold_at_k[sk] = 0.0
        elif gold_rank is None or gold_rank > k:
            # Gold not in top-k but a hard negative is: the near-miss won
            # the slot the gold should have had.
            outranks_gold_at_k[sk] = 1.0
        else:
            outranks_gold_at_k[sk] = 1.0 if hard_rank < gold_rank else 0.0

    return {
        "gold_rank": gold_rank,
        "hard_negative_rank": hard_rank,
        "out_of_coverage": out_of_coverage,
        "selected_at_k": selected_at_k,
        "outranks_gold_at_k": outranks_gold_at_k,
    }


def aggregate_hard_negative_metrics(
    per_query: list[dict[str, Any]], k_values: list[int]
) -> dict[str, Any]:
    if not per_query:
        return {
            "num_queries": 0,
            "hard_negative_selected_at_k": {str(k): 0.0 for k in k_values},
            "hard_negative_outranks_gold_at_k": {str(k): 0.0 for k in k_values},
            "hard_negative_outranks_gold_in_coverage_at_k": {
                str(k): 0.0 for k in k_values
            },
            "in_coverage_queries": 0,
            "gold_beyond_cutoff_rate": 0.0,
        }
    in_coverage = [m for m in per_query if not m["out_of_coverage"]]
    return {
        "num_queries": len(per_query),
        "hard_negative_selected_at_k": {
            str(k): mean(m["selected_at_k"][str(k)] for m in per_query)
            for k in k_values
        },
        "hard_negative_outranks_gold_at_k": {
            str(k): mean(m["outranks_gold_at_k"][str(k)] for m in per_query)
            for k in k_values
        },
        # Same rate restricted to samples whose gold *could* enter the window.
        # Compare this across conditions: the overall rate also moves when a
        # near-miss leaves top-k while gold stays out, which is not
        # discrimination. Empty numerator/denominator when nothing is covered.
        "hard_negative_outranks_gold_in_coverage_at_k": {
            str(k): (
                mean(m["outranks_gold_at_k"][str(k)] for m in in_coverage)
                if in_coverage
                else 0.0
            )
            for k in k_values
        },
        "in_coverage_queries": len(in_coverage),
        "gold_beyond_cutoff_rate": mean(
            1.0 if m["out_of_coverage"] else 0.0 for m in per_query
        ),
    }


def evaluate_skillfeed_queries(
    adapter: MemFlowSkillFeedAdapter,
    queries: list[SkillFeedQuery],
    k_values: list[int],
    *,
    rerank: bool,
) -> SkillFeedEvaluationResult:
    """Run one condition over all queries (sequential single-string searches).

    Sequential by design: list-batch search bypasses the reranker, which is
    one of the two conditions under evaluation.
    """
    if not k_values:
        raise ValueError("k_values must contain at least one positive integer")
    top_k = max(k_values)

    total = len(queries)
    print(
        f"Starting SkillFeed evaluation of {total} queries "
        f"(rerank={'on' if rerank else 'off'})..."
    )

    all_metrics: list[dict[str, Any]] = []
    hard_metrics: list[dict[str, Any]] = []
    by_label: dict[str, list[dict[str, Any]]] = {}
    query_results: list[dict[str, Any]] = []

    for index, query in enumerate(queries, start=1):
        retrieved = adapter.retrieve(
            query.query,
            k=top_k,
            rerank=rerank,
        )
        retrieved_ids = [str(item["skill_id"]) for item in retrieved]

        metrics = compute_binary_ir_metrics(
            retrieved_ids=retrieved_ids,
            relevant_ids=query.relevant_skill_ids,
            k_values=k_values,
        )
        hard = compute_hard_negative_metrics(
            retrieved_ids=retrieved_ids,
            relevant_ids=set(query.relevant_skill_ids),
            hard_negative_ids=set(query.hard_negative_skill_ids),
            k_values=k_values,
        )
        all_metrics.append(metrics)
        hard_metrics.append(hard)
        by_label.setdefault(query.label_type, []).append(metrics)

        query_results.append(
            {
                "sample_id": query.sample_id,
                "split_group_id": query.split_group_id,
                "label_type": query.label_type,
                "category": query.category,
                "query": query.query,
                "relevant_skill_ids": query.relevant_skill_ids,
                "hard_negative_skill_ids": query.hard_negative_skill_ids,
                "retrieved": [
                    {"rank": rank, **item} for rank, item in enumerate(retrieved, 1)
                ],
                "metrics": {**metrics, "hard_negative": hard},
            }
        )

        if index % max(1, total // 10) == 0 or index == total:
            pct = (index / total) * 100 if total else 100.0
            print(f"\rProgress: {index}/{total} ({pct:.1f}%)", end="", flush=True)
    print()

    return SkillFeedEvaluationResult(
        overall_metrics=aggregate_query_metrics(all_metrics, k_values),
        label_stratified_metrics={
            label: aggregate_query_metrics(metrics, k_values)
            for label, metrics in sorted(by_label.items())
        },
        hard_negative_metrics=aggregate_hard_negative_metrics(hard_metrics, k_values),
        query_results=query_results,
    )


def _gold_ranks(query_results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Extract {sample_id: {rank, label_type}} from one run's query results.

    Prefers the stored gold rank (already computed within the evaluated
    cutoff) and falls back to scanning the ranked list, so a results file
    written by an older harness version still compares.
    """
    ranks: dict[str, dict[str, Any]] = {}
    for result in query_results:
        hard = result.get("metrics", {}).get("hard_negative", {})
        rank = hard.get("gold_rank")
        if rank is None and "gold_rank" not in hard:
            rank = _first_rank(
                [str(item["skill_id"]) for item in result.get("retrieved", [])],
                set(result.get("relevant_skill_ids", [])),
            )
        ranks[str(result["sample_id"])] = {
            "rank": rank,
            "label_type": result.get("label_type", ""),
        }
    return ranks


def build_flip_report(
    baseline_results: list[dict[str, Any]],
    augmented_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare per-sample gold ranks between two runs of the same query set.

    Positive ``delta`` means the gold skill moved *closer* to rank 1 under
    augmentation (baseline_rank - augmented_rank; missing = worse than any
    retrieved position, treated as None). Samples present in only one run are
    skipped with a count so partial runs cannot silently skew the report.

    ``mean_rank_delta`` averages only pairs where both ranks are known: a
    pair missing gold on both sides carries no movement signal, and treating
    missing as +inf there would yield inf - inf = nan and poison the mean
    for every real run (out-of-coverage samples are a normal minority).
    One-sided misses stay in ``num_compared`` and the flip tallies —
    entering or leaving the window *is* signal — but cannot contribute a
    finite delta. The mean is ``None`` when no pair is rank-comparable.
    """
    baseline = _gold_ranks(baseline_results)
    augmented = _gold_ranks(augmented_results)
    shared = sorted(set(baseline) & set(augmented))
    # Every sample in exactly one run was uncomparable (symmetric difference
    # already counts each one once).
    skipped = len(set(baseline) ^ set(augmented))

    flips_improved: list[dict[str, Any]] = []
    flips_regressed: list[dict[str, Any]] = []
    label_tallies: dict[str, dict[str, int]] = {}
    total_delta = 0.0
    compared = 0
    # Pairs where both runs found a rank — the only ones with a finite delta.
    rank_comparable = 0

    for sample_id in shared:
        before = baseline[sample_id]["rank"]
        after = augmented[sample_id]["rank"]
        label = baseline[sample_id]["label_type"] or "unknown"
        tally = label_tallies.setdefault(
            label, {"improved": 0, "regressed": 0, "unchanged": 0}
        )
        # Treat "not retrieved at all" as +inf for ordering, None for output.
        before_sort = before if before is not None else math.inf
        after_sort = after if after is not None else math.inf
        delta = before_sort - after_sort
        # Both-missing gives inf - inf = nan (and nan is not inf!) — it has
        # no movement signal and must never enter the mean. One-sided misses
        # are ±inf: real flips, but with no finite delta to contribute.
        finite_delta = delta if math.isfinite(delta) else None
        entry = {
            "sample_id": sample_id,
            "label_type": label,
            "baseline_rank": before,
            "augmented_rank": after,
            "delta": finite_delta,
        }
        compared += 1
        if finite_delta is not None:
            rank_comparable += 1
            total_delta += finite_delta
        if after_sort < before_sort:
            tally["improved"] += 1
            flips_improved.append(entry)
        elif after_sort > before_sort:
            tally["regressed"] += 1
            flips_regressed.append(entry)
        else:
            tally["unchanged"] += 1

    return {
        "num_compared": compared,
        "num_skipped_unshared": skipped,
        "num_improved": len(flips_improved),
        "num_regressed": len(flips_regressed),
        "num_unchanged": compared - len(flips_improved) - len(flips_regressed),
        "num_rank_comparable": rank_comparable,
        "mean_rank_delta": total_delta / rank_comparable if rank_comparable else None,
        "by_label": label_tallies,
        # Most dramatic case studies first: a baseline rank of None (gold was
        # outside the retrieval window) is the largest possible gain, so it
        # sorts ahead of every finite rank; likewise an augmented None (gold
        # fell out of the window) leads the regression list.
        "flips_improved": sorted(
            flips_improved,
            key=lambda e: -(e["baseline_rank"] if e["baseline_rank"] else math.inf),
        ),
        "flips_regressed": sorted(
            flips_regressed,
            key=lambda e: -(e["augmented_rank"] if e["augmented_rank"] else math.inf),
        ),
    }
