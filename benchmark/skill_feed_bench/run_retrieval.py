#!/usr/bin/env python3
# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Run the SkillFeed A/B retrieval matrix.

Conditions (each writes its own results JSON with the condition in the name):

    dense           ① dense retrieval only (rerank off)
    dense_rerank    ② + reranker pipeline

Both share one dense retrieval base by default (``--retrieval-mode dense``),
so the ②−① delta isolates the reranker. Queries run as single strings in file
order — list-batch search bypasses the reranker, the stage under test. When a
run includes both conditions, a rank-flip report (① vs ②) is saved into the
reranked condition's JSON.

Usage:
    uv run benchmark/skill_feed_bench/run_retrieval.py --conditions all \
        --k-values 1 5 10

    # Counterfactual subset only (twin queries where query text alone cannot
    # decide the gold skill):
    uv run benchmark/skill_feed_bench/run_retrieval.py \
        --conditions dense_rerank --label-filter persona_counterfactual

Any rerank condition requires MEMFLOW_RERANKER_PIPELINE in the environment
(.env is loaded from the repo root).

Evaluation runs against the shared fingerprint-named benchmark collection
computed by ``benchmark/preparation.py`` (the same one
``memflow-bench --suite skillfeed`` uses), seeded by ``run_seeding.py`` or by
the unified command. The collection must already exist and be complete;
this script never seeds.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Add repo root to path before other imports
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

from dotenv import load_dotenv  # noqa: E402

from benchmark import preparation  # noqa: E402
from benchmark.skill_feed_bench.adapter import (  # noqa: E402
    DEFAULT_CORPUS_MODE,
    MemFlowSkillFeedAdapter,
    load_skillfeed_queries,
)
from benchmark.skill_feed_bench.evaluation import (  # noqa: E402
    build_flip_report,
    evaluate_skillfeed_queries,
)

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_TEST_JSONL = SCRIPT_DIR / "data" / "SkillFeed" / "test.jsonl"
DEFAULT_RESULTS_DIR = SCRIPT_DIR.parent.parent / "results"

CONDITIONS: dict[str, dict[str, bool]] = {
    # condition -> rerank on/off
    "dense": {"rerank": False},
    "dense_rerank": {"rerank": True},
}

# Config that changes results — recorded so every results JSON is
# self-describing (mirrors skill_ret_bench's rationale).
_ENV_SNAPSHOT_KEYS = (
    "MEMFLOW_BACKEND",
    "QDRANT_COLLECTION_NAME",
    "VECTOR_EMBEDDING_MODEL",
    "VECTOR_EMBEDDING_DIMENSIONS",
    "MEMFLOW_HYBRID_SEARCH_ENABLED",
    "MEMFLOW_RERANKER_PIPELINE",
    "MEMFLOW_RERANKER_FETCH_TOP_K",
    "MEMFLOW_RERANKER_CE_TOP_K",
    "MEMFLOW_RERANKER_LLM_TOP_K",
    "RERANKER_CE_MODEL",
    "RERANKER_CE_API_BASE",
    "RERANKER_LLM_PROVIDER",
    "RERANKER_LLM_MODEL",
    "RERANKER_LLM_API_BASE",
    "RERANKER_LLM_TEMPERATURE",
    # Knobs the sibling harness records and this run demonstrably varies:
    # rerank shaping, and anything that rewrites the query embedding
    # directly. No *_API_KEY keys — the snapshot must stay safe to publish
    # with the results.
    "MEMFLOW_RERANKER_SCOPE",
    "MEMFLOW_RERANKER_DOC_CAP",
    "MEMFLOW_RERANKER_TIMEOUT",
    "VECTOR_EMBEDDING_QUERY_INSTRUCTION",
)


def _load_env_file(env_path: str | None = None) -> None:
    path = Path(env_path or ".env")
    if path.exists():
        load_dotenv(dotenv_path=path, override=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SkillFeed A/B retrieval evaluation (dense vs dense+rerank)."
    )
    parser.add_argument(
        "--test-jsonl-path",
        type=Path,
        default=DEFAULT_TEST_JSONL,
        help=f"Path to SkillFeed test.jsonl (default: {DEFAULT_TEST_JSONL})",
    )
    parser.add_argument(
        "--corpus-mode",
        choices=("gt+hardneg", "gt"),
        default=DEFAULT_CORPUS_MODE,
        help="Which eval-file skills the collection was seeded with (default: "
        "gt+hardneg); each mode has its own fingerprint-named collection",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=[*CONDITIONS, "all"],
        default=["all"],
        help="Which A/B conditions to run (default: both, in order)",
    )
    parser.add_argument(
        "--k-values",
        nargs="+",
        type=int,
        default=[1, 5, 10],
        help="K values for metrics; retrieval depth = max (default: 1 5 10)",
    )
    parser.add_argument(
        "--label-filter",
        choices=("matched", "persona_counterfactual"),
        default=None,
        help="Evaluate only one label_type subset",
    )
    parser.add_argument(
        "--include-core-requirements",
        action="store_true",
        help="Append task.core_requirements to the query text",
    )
    parser.add_argument(
        "--retrieval-mode",
        choices=("dense", "env"),
        default="dense",
        help="dense (default): force dense retrieval for every condition so "
        "the delta isolates the reranker; env: honor "
        "MEMFLOW_HYBRID_SEARCH_ENABLED (all conditions share it then)",
    )
    parser.add_argument(
        "--max-queries", type=int, default=None, help="Evaluate first N queries"
    )
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--results-filename", default=None)
    return parser.parse_args()


def _resolve_conditions(requested: list[str]) -> list[str]:
    if "all" in requested:
        return list(CONDITIONS)
    # dict.fromkeys: order-preserving dedupe, same rationale as skill_ret_bench
    return list(dict.fromkeys(requested))


def _probe_reranker(memflow: Any) -> None:
    """Fail loudly when the reranker would silently degrade to retrieval order.

    ``MemFlow._get_rerank_pipeline`` substitutes ``NoopReranker`` when the
    configured pipeline fails to build (dead endpoint, bad model name). The
    A/B would then measure ② ≡ ① while the results JSON still records the
    intended pipeline. Forcing construction here surfaces the failure before
    any query is paid for.
    """
    from memflow.reranker import NoopReranker

    pipeline = memflow._get_rerank_pipeline()
    if pipeline is None or isinstance(pipeline, NoopReranker):
        raise SystemExit(
            "Rerank conditions selected but the reranker pipeline failed to "
            "build (NoopReranker substituted) — ② would silently duplicate "
            "①. Check RERANKER_* config/endpoints or drop the rerank "
            "condition. See the 'Reranker pipeline ... failed to build' "
            "warning above for the underlying error."
        )
    print(f"Reranker probe OK: pipeline={pipeline!r}")


def main() -> None:
    _load_env_file(str(REPO_ROOT / ".env"))
    args = _parse_args()

    conditions = _resolve_conditions(args.conditions)
    k_values = sorted({k for k in args.k_values if k > 0})
    if not k_values:
        raise SystemExit("--k-values must contain at least one positive integer")
    top_k = max(k_values)

    need_rerank = any(CONDITIONS[c]["rerank"] for c in conditions)
    pipeline = (os.environ.get("MEMFLOW_RERANKER_PIPELINE") or "none").strip().lower()
    if need_rerank and pipeline in ("", "none"):
        raise SystemExit(
            "Rerank conditions selected but MEMFLOW_RERANKER_PIPELINE is "
            "unset/none — condition ② would silently duplicate ①. "
            "Configure the reranker (.env) or select dense only."
        )

    print("\n=== Starting SkillFeed Retrieval Evaluation ===")
    print(f"test.jsonl: {args.test_jsonl_path}")
    print(f"Conditions: {' -> '.join(conditions)}")
    print(f"K values: {k_values}  |  label filter: {args.label_filter or 'none'}")
    print(f"Retrieval base: {args.retrieval_mode}")

    dataset = dataclasses.replace(
        preparation.ensure_dataset(REPO_ROOT, "skillfeed"),
        corpus_mode=args.corpus_mode,
        # Evaluate against this invocation's own eval file.
        corpus_path=args.test_jsonl_path,
        queries_path=args.test_jsonl_path,
    )

    queries = load_skillfeed_queries(
        args.test_jsonl_path,
        label_filter=args.label_filter,
        include_core_requirements=args.include_core_requirements,
        max_queries=args.max_queries,
    )
    if not queries:
        raise SystemExit("No eval queries loaded; check --test-jsonl-path.")
    print(f"Queries: {len(queries)}")

    with preparation.prepared_benchmark(
        dataset,
        mode="dense" if args.retrieval_mode == "dense" else None,
        seed=False,
    ) as prepared:
        if need_rerank:
            _probe_reranker(prepared.memflow)

        adapter = MemFlowSkillFeedAdapter(
            memflow=prepared.memflow,
            user_id=preparation.USER_ID,
            corpus_size=prepared.corpus_size,
            backend="qdrant",
        )
        print(f"Collection: {prepared.collection_name}")
        print(f"Corpus size: {prepared.corpus_size}")

        args.results_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        base_name = args.results_filename or "skillfeed_retrieval"

        results_by_condition: dict[str, list[dict[str, Any]]] = {}
        for condition in conditions:
            spec = CONDITIONS[condition]
            start = time.perf_counter()
            eval_result = evaluate_skillfeed_queries(
                adapter,
                queries,
                k_values,
                rerank=spec["rerank"],
            )
            elapsed = time.perf_counter() - start
            results_by_condition[condition] = eval_result.query_results

            payload: dict[str, Any] = {
                "benchmark_name": "skill_feed_bench",
                "run_mode": "retrieval_evaluation",
                "condition": condition,
                "condition_spec": spec,
                "system_name": adapter.get_system_name(),
                "system_info": adapter.get_system_info(),
                "settings": {
                    "test_jsonl_path": str(args.test_jsonl_path),
                    "corpus_mode": args.corpus_mode,
                    "user_id": preparation.USER_ID,
                    "k_values": k_values,
                    "top_k": top_k,
                    "label_filter": args.label_filter,
                    "include_core_requirements": args.include_core_requirements,
                    "retrieval_mode": args.retrieval_mode,
                    "max_queries": args.max_queries,
                    "collection_name": prepared.collection_name,
                    "corpus_fingerprint": prepared.fingerprint,
                    "env_snapshot": {k: os.environ.get(k) for k in _ENV_SNAPSHOT_KEYS},
                },
                "corpus_stats": {"corpus_size": prepared.corpus_size},
                "query_bank_stats": {"num_queries_evaluated": len(queries)},
                "overall_metrics": eval_result.overall_metrics,
                "label_stratified_metrics": eval_result.label_stratified_metrics,
                "hard_negative_metrics": eval_result.hard_negative_metrics,
                "execution_time_seconds": elapsed,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "query_results": eval_result.query_results,
            }

            # The reranked condition reports its rank movement against the
            # dense baseline when both ran in this invocation.
            baseline = "dense" if condition == "dense_rerank" else None
            if baseline and baseline in results_by_condition:
                payload["flip_report"] = build_flip_report(
                    results_by_condition[baseline], eval_result.query_results
                )

            output_path = args.results_dir / f"{base_name}_{stamp}_{condition}.json"
            output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

            overall = eval_result.overall_metrics
            cf = eval_result.label_stratified_metrics.get("persona_counterfactual", {})
            hard = eval_result.hard_negative_metrics
            print(f"\n=== SkillFeed Summary [{condition}] ===")
            print(f"MRR: {overall.get('mrr', 0.0):.4f}")
            for k in k_values:
                sk = str(k)
                print(
                    f"k={k}: Hit={overall.get('hit_at_k', {}).get(sk, 0.0):.4f}  "
                    f"R@k={overall.get('recall_at_k', {}).get(sk, 0.0):.4f}  "
                    f"NDCG={overall.get('ndcg_at_k', {}).get(sk, 0.0):.4f}  "
                    f"HN-sel={hard.get('hard_negative_selected_at_k', {}).get(sk, 0.0):.4f}  "
                    f"HN>gold={hard.get('hard_negative_outranks_gold_at_k', {}).get(sk, 0.0):.4f}"
                )
            if cf:
                print(
                    f"counterfactual subset (n={cf.get('num_queries', 0)}): "
                    f"MRR={cf.get('mrr', 0.0):.4f}  "
                    f"R@{k_values[-1]}="
                    f"{cf.get('recall_at_k', {}).get(str(k_values[-1]), 0.0):.4f}"
                )
            if "flip_report" in payload:
                report = payload["flip_report"]
                mean = report["mean_rank_delta"]
                mean_text = f"{mean:+.2f}" if mean is not None else "n/a"
                print(
                    f"flip vs {baseline}: +{report['num_improved']} improved, "
                    f"-{report['num_regressed']} regressed, "
                    f"mean Δrank={mean_text} "
                    f"(over {report['num_rank_comparable']} rank-comparable)"
                )
            print(f"Saved results: {output_path}")


if __name__ == "__main__":
    main()
