# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Prepare and evaluate the full SkillRet and SkillReason benchmark corpora."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
import re
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


class BenchmarkError(RuntimeError):
    """A credential-free diagnostic suitable for the CLI."""


def _checkout_root() -> Path:
    root = Path(__file__).resolve().parents[1]
    markers = (
        root / "pyproject.toml",
        root / "memflow" / "manager.py",
        root / "benchmark" / "skill_ret_bench" / "evaluation.py",
        root / "benchmark" / "skill_reason_bench" / "evaluation.py",
    )
    if not (root / ".git").exists() or not all(p.is_file() for p in markers):
        raise BenchmarkError(
            "memflow-bench requires a MemFlow development checkout. "
            "Run `uv sync --group dev` and `uv run memflow-bench` in that checkout."
        )
    return root


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="memflow-bench",
        description="Prepare and evaluate SkillRet, then SkillReason (full corpora).",
    )
    parser.add_argument("--suite", choices=("skillret", "skillreason", "skillfeed"))
    parser.add_argument(
        "--mode",
        choices=("dense", "hybrid"),
        help="Retrieval mode; defaults to the current SDK configuration.",
    )
    parser.add_argument(
        "--sample",
        type=_positive_int,
        metavar="N",
        help="Randomly sample N queries per suite; the corpus remains complete.",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Sampling seed (default: 42)."
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Confirm deletion and rebuild selected dedicated benchmark collections.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Allow --rebuild deletion without prompting; required without a TTY.",
    )
    args = parser.parse_args(argv)
    if args.yes and not args.rebuild:
        parser.error("--yes requires --rebuild")
    return args


@contextmanager
def _checkout_environment(root: Path):
    from dotenv import load_dotenv

    existing = set(os.environ)
    try:
        load_dotenv(root / ".env", override=False)
        yield
    finally:
        # Keep programmatic invocations independent without overwriting exports.
        for key in set(os.environ) - existing:
            del os.environ[key]


@contextmanager
def _safe_diagnostics():
    """Redact credentials in SDK diagnostics for this command, including threads."""
    previous_factory = logging.getLogRecordFactory()
    placeholders = {"", "none", "null", "unused", "changeme", "your-api-key"}
    secrets = sorted(
        {
            value
            for key, value in os.environ.items()
            if key.upper().endswith(("API_KEY", "TOKEN", "PASSWORD", "SECRET"))
            and value.lower() not in placeholders
        },
        key=len,
        reverse=True,
    )

    def redact(text: str) -> str:
        text = re.sub(
            r"https?://[^\s<>\"']+", "[redacted URL]", text, flags=re.IGNORECASE
        )
        for secret in secrets:
            text = text.replace(secret, "[redacted]")
        return text

    def record_factory(*args, **kwargs):
        record = previous_factory(*args, **kwargs)
        record.msg = redact(record.getMessage())
        record.args = ()
        if record.exc_info:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
            record.exc_info = None
        if record.exc_text:
            record.exc_text = redact(record.exc_text)
        if record.stack_info:
            record.stack_info = redact(record.stack_info)
        return record

    logging.setLogRecordFactory(record_factory)
    try:
        yield
    finally:
        logging.setLogRecordFactory(previous_factory)


@dataclass(frozen=True)
class _SkillFeedQueryView:
    """Adapts SkillFeedQuery to the generic runner validation interface."""

    query_id: str
    query: str
    relevant_skill_ids: list[str]
    inner: Any


def _load_queries(dataset: Any, sample: int | None, seed: int):
    if dataset.suite == "skillfeed":
        from benchmark.skill_feed_bench.adapter import load_skillfeed_queries

        skillfeed_queries = load_skillfeed_queries(dataset.queries_path)
        total = len(skillfeed_queries)
        if not total:
            raise BenchmarkError(
                "skillfeed: the eval file yielded no usable queries; reinstall test.jsonl."
            )
        queries = [
            _SkillFeedQueryView(
                query_id=query.sample_id,
                query=query.query,
                relevant_skill_ids=query.relevant_skill_ids,
                inner=query,
            )
            for query in skillfeed_queries
        ]
        ids = [q.query_id for q in queries]
        if len(set(ids)) != len(ids):
            raise BenchmarkError(
                "skillfeed: eval file contains duplicate sample_id values."
            )
        if sample is not None:
            if sample > total:
                raise BenchmarkError(
                    f"skillfeed: --sample {sample} exceeds the {total} available queries."
                )
            queries = random.Random(seed).sample(queries, sample)
        return queries, total
    if dataset.suite == "skillret":
        from benchmark.skill_ret_bench.evaluation import (
            count_query_bank_records as count,
        )
        from benchmark.skill_ret_bench.evaluation import (
            load_skill_ret_query_bank as load,
        )
    else:
        from benchmark.skill_reason_bench.evaluation import (
            count_query_records as count,
        )
        from benchmark.skill_reason_bench.evaluation import (
            load_skill_reason_queries as load,
        )
    queries = load(dataset.queries_path)
    total = count(dataset.queries_path)
    if not queries or total != len(queries):
        raise BenchmarkError(
            f"{dataset.suite}: the query file is empty or contains invalid records. "
            "Restore the complete dataset before running the benchmark."
        )
    ids = [q.query_id for q in queries]
    if len(set(ids)) != len(ids) or any(
        not q.query_id or not q.relevant_skill_ids for q in queries
    ):
        raise BenchmarkError(
            f"{dataset.suite}: queries require unique nonempty IDs and relevant skill IDs."
        )
    if sample is not None:
        if sample > total:
            raise BenchmarkError(
                f"{dataset.suite}: --sample {sample} exceeds the {total} available queries."
            )
        queries = random.Random(seed).sample(queries, sample)
    return queries, total


def _evaluate_skillfeed(
    dataset: Any,
    prepared: Any,
    queries: list[Any],
    total: int,
    args: argparse.Namespace,
):
    """Run the SkillFeed A/B conditions (dense, dense+rerank) sequentially.

    The rerank condition requires a configured reranker; the standalone
    harness fails loudly rather than silently duplicating the dense run, and
    this path mirrors that contract.
    """
    from benchmark.skill_feed_bench import run_retrieval as skillfeed_module
    from benchmark.skill_feed_bench.adapter import MemFlowSkillFeedAdapter
    from benchmark.skill_feed_bench.evaluation import (
        build_flip_report,
        evaluate_skillfeed_queries,
    )

    pipeline = (os.environ.get("MEMFLOW_RERANKER_PIPELINE") or "none").strip().lower()
    rerank_enabled = pipeline not in ("", "none")
    if not rerank_enabled:
        print(
            "skillfeed: MEMFLOW_RERANKER_PIPELINE is unset — running the dense "
            "condition only (the dense+rerank condition would duplicate dense). "
            "Configure RERANKER_* settings to run both.",
            flush=True,
        )
    conditions = ["dense", "dense_rerank"] if rerank_enabled else ["dense"]
    k_values = [1, 5, 10]

    adapter = MemFlowSkillFeedAdapter(
        memflow=prepared.memflow,
        user_id="benchmark",
        corpus_size=prepared.corpus_size,
        backend="qdrant",
    )
    if rerank_enabled:
        skillfeed_module._probe_reranker(prepared.memflow)

    skillfeed_queries = [query.inner for query in queries]
    mode = "hybrid" if prepared.memflow._hybrid_search_enabled else "dense"
    payloads: list[dict[str, Any]] = []
    results_by_condition: dict[str, list[dict[str, Any]]] = {}
    for condition in conditions:
        rerank = condition == "dense_rerank"
        start = time.perf_counter()
        result = evaluate_skillfeed_queries(
            adapter, skillfeed_queries, k_values, rerank=rerank
        )
        elapsed = time.perf_counter() - start
        if len(result.query_results) != len(skillfeed_queries):
            raise BenchmarkError(
                f"skillfeed: retrieval returned an incomplete query result set "
                f"for condition {condition!r}."
            )
        results_by_condition[condition] = result.query_results
        payload: dict[str, Any] = {
            "benchmark_name": "skill_feed_bench",
            "run_mode": "retrieval_evaluation",
            "condition": condition,
            "condition_spec": {"rerank": rerank},
            "system_name": adapter.get_system_name(),
            "system_info": adapter.get_system_info(),
            "settings": {
                "user_id": "benchmark",
                "k_values": k_values,
                "backend": "qdrant",
                "sample": args.sample,
                "seed": args.seed,
                "query_ids": [q.sample_id for q in skillfeed_queries],
                "mode": mode,
                "requested_mode": args.mode,
                "collection_name": prepared.collection_name,
                "corpus_fingerprint": prepared.fingerprint,
                "executed_path": "memflow.search",
                "query_instruction": prepared.memflow.store._query_instruction,
                "embedding_model": prepared.memflow.store._emb_model,
                "env_snapshot": {
                    key: (None if key.endswith("_API_BASE") else os.environ.get(key))
                    for key in skillfeed_module._ENV_SNAPSHOT_KEYS
                },
            },
            "corpus_stats": {"corpus_size": prepared.corpus_size},
            "query_bank_stats": {
                "num_queries_total": total,
                "num_queries_evaluated": len(skillfeed_queries),
            },
            "overall_metrics": result.overall_metrics,
            "label_stratified_metrics": result.label_stratified_metrics,
            "hard_negative_metrics": result.hard_negative_metrics,
            "execution_time_seconds": elapsed,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "query_results": result.query_results,
        }
        baseline = "dense" if condition == "dense_rerank" else None
        if baseline and baseline in results_by_condition:
            payload["flip_report"] = build_flip_report(
                results_by_condition[baseline], result.query_results
            )
        payloads.append(payload)

    def print_summary(payload: dict[str, Any]) -> None:
        overall = payload["overall_metrics"]
        cf = payload["label_stratified_metrics"].get("persona_counterfactual", {})
        hard = payload["hard_negative_metrics"]
        print(f"\n=== SkillFeed Summary [{payload['condition']}] ===")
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
        report = payload.get("flip_report")
        if report:
            mean = report["mean_rank_delta"]
            mean_text = f"{mean:+.2f}" if mean is not None else "n/a"
            print(
                f"flip vs dense: +{report['num_improved']} improved, "
                f"-{report['num_regressed']} regressed, "
                f"mean Δrank={mean_text} "
                f"(over {report['num_rank_comparable']} rank-comparable)"
            )

    return payloads, print_summary


def _evaluate(
    dataset: Any,
    prepared: Any,
    queries: list[Any],
    total: int,
    args: argparse.Namespace,
):
    from benchmark.skill_reason_bench import run_retrieval as reason
    from benchmark.skill_ret_bench import run_retrieval as ret

    is_ret = dataset.suite == "skillret"
    module = ret if is_ret else reason
    adapter_type = (
        ret.MemFlowSkillRetAdapter if is_ret else reason.MemFlowSkillReasonAdapter
    )
    evaluator = (
        ret.evaluate_skill_ret_queries_async
        if is_ret
        else reason.evaluate_skill_reason_queries_async
    )
    k_values = [1, 3, 5, 10] if is_ret else [1, 5, 10, 20]
    adapter = adapter_type(
        memflow=prepared.memflow,
        user_id="benchmark",
        corpus_size=prepared.corpus_size,
        backend="qdrant",
    )
    start = time.perf_counter()
    result = asyncio.run(
        evaluator(
            retrieval_system=adapter,
            queries=queries,
            k_values=k_values,
            top_k=max(k_values),
            max_concurrency=64,
        )
    )
    elapsed = time.perf_counter() - start
    if len(result.query_results) != len(queries):
        raise BenchmarkError(
            f"{dataset.suite}: retrieval returned an incomplete query result set."
        )
    mode = "hybrid" if prepared.memflow._hybrid_search_enabled else "dense"
    settings = {
        "user_id": "benchmark",
        "k_values": k_values,
        "max_queries": args.sample,
        "backend": "qdrant",
        "sync_mode": False,
        "max_concurrency": 64,
        "sample": args.sample,
        "seed": args.seed,
        "query_ids": [q.query_id for q in queries],
        "mode": mode,
        "requested_mode": args.mode,
        "collection_name": prepared.collection_name,
        "corpus_fingerprint": prepared.fingerprint,
        "executed_path": "memflow.search",
        "query_instruction": prepared.memflow.store._query_instruction,
    }
    if is_ret:
        # API endpoint strings can contain userinfo or tokens. Keep the legacy
        # snapshot keys while omitting endpoint values from result artifacts.
        settings.update(
            {
                "top_k": max(k_values),
                "query_bank_path": str(dataset.queries_path),
                "reranker_env": {
                    key: None if key.endswith("_API_BASE") else os.environ.get(key)
                    for key in ret._RERANKER_ENV_KEYS
                },
                "reranker_effective": ret._reranker_effective(),
            }
        )
    else:
        settings.update(
            {
                "queries_path": str(dataset.queries_path),
                "embedding_model": prepared.memflow.store._emb_model,
            }
        )
    payload = {
        "benchmark_name": "skill_ret_bench" if is_ret else "skill_reason_bench",
        "run_mode": "retrieval_evaluation",
        "system_name": adapter.get_system_name(),
        "system_info": adapter.get_system_info(),
        "settings": settings,
        "corpus_stats": {"corpus_size": prepared.corpus_size},
        "query_bank_stats": {
            "num_queries_total": total,
            "num_queries_evaluated": len(queries),
            "max_queries": args.sample,
        },
        "overall_metrics": result.overall_metrics,
        "execution_time_seconds": elapsed,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "query_results": result.query_results,
    }
    if is_ret:
        payload["category_stratified_metrics"] = result.category_stratified_metrics
    else:
        payload["official_metrics"] = result.official_metrics
        payload["domain_stratified_metrics"] = result.domain_stratified_metrics
    return payload, module, k_values


def _save_skillfeed_results(root: Path, payloads: list[dict[str, Any]]) -> None:
    results_dir = root / "results"
    results_dir.mkdir(exist_ok=True)
    for payload in payloads:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output = (
            results_dir
            / f"skillfeed_retrieval_{stamp}_{payload['condition']}_{uuid4().hex[:8]}.json"
        )
        temporary = output.with_suffix(".json.tmp")
        try:
            temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            temporary.replace(output)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        print(f"Saved results: {output}")


def _save_results(
    root: Path, suite: str, payload: dict[str, Any], module: Any, k_values: list[int]
):
    results_dir = root / "results"
    results_dir.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output = results_dir / f"{suite}_retrieval_{stamp}_{uuid4().hex}.json"
    temporary = output.with_suffix(".json.tmp")
    predictions = output.with_name(f"{output.stem}_predictions.jsonl")
    predictions_tmp = predictions.with_suffix(".jsonl.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if suite == "skillreason":
            module.write_official_predictions_jsonl(
                predictions_tmp, module._ranked_ids_by_query(payload["query_results"])
            )
            predictions_tmp.replace(predictions)
        temporary.replace(output)
    except BaseException:
        for path in (temporary, predictions_tmp, predictions):
            path.unlink(missing_ok=True)
        raise

    if suite == "skillret":
        module._print_summary(
            system_name=payload["system_name"],
            system_info=payload["system_info"],
            corpus_size=payload["corpus_stats"]["corpus_size"],
            num_queries=len(payload["query_results"]),
            execution_time=payload["execution_time_seconds"],
            overall=payload["overall_metrics"],
            k_values=k_values,
        )
    else:
        module._print_summary(
            system_info=payload["system_info"],
            num_queries=len(payload["query_results"]),
            overall_metrics=payload["overall_metrics"],
            official_metrics=payload["official_metrics"],
            k_values=k_values,
        )
        print(f"Saved official-format predictions: {predictions}")
    print(f"Saved results: {output}")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    suite = args.suite or "skillret"
    phase = "checkout validation"
    try:
        root = _checkout_root()
        from benchmark.preparation import (
            PreparationError,
            ensure_dataset,
            prepared_benchmark,
        )

        with _checkout_environment(root), _safe_diagnostics():
            for suite in [args.suite] if args.suite else ["skillret", "skillreason"]:
                print(f"\n=== {suite}: preparing full corpus ===")
                phase = "dataset preparation"
                dataset = ensure_dataset(root, suite)
                phase = "query validation"
                queries, total = _load_queries(dataset, args.sample, args.seed)
                phase = "collection preparation"
                with prepared_benchmark(
                    dataset,
                    mode=args.mode,
                    rebuild=args.rebuild,
                    assume_yes=args.yes,
                ) as prepared:
                    phase = "retrieval"
                    if suite == "skillfeed":
                        payloads, print_summary = _evaluate_skillfeed(
                            dataset, prepared, queries, total, args
                        )
                    else:
                        payload, module, k_values = _evaluate(
                            dataset, prepared, queries, total, args
                        )
                    if suite != "skillfeed":
                        phase = "saving results"
                        _save_results(root, suite, payload, module, k_values)
                    else:
                        for payload in payloads:
                            print_summary(payload)
                        phase = "saving results"
                        _save_skillfeed_results(root, payloads)
    except BenchmarkError as exc:
        print(f"memflow-bench: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(
            "memflow-bench: interrupted; completed suite outputs are preserved.",
            file=sys.stderr,
        )
        return 130
    except Exception as exc:
        # Only preparation's own diagnostics are safe to expose. SDK/HTTP
        # exception messages can include authenticated URLs or request headers.
        if "PreparationError" in locals() and isinstance(exc, PreparationError):
            detail = str(exc)
        else:
            detail = (
                f"{type(exc).__name__}; check dataset files, service health and SDK settings "
                "in the checkout .env or exported environment."
            )
        print(f"memflow-bench: {suite} {phase} failed: {detail}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
