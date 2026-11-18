#!/usr/bin/env python3
# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Seed the SkillFeed corpus into MemFlow.

The corpus is reconstructed from the eval file itself — every sample embeds
full skill bodies — so only ``test.jsonl`` is needed (install via
``benchmark/install_benchmark.py skill_feed_bench``).

Usage:
    uv run benchmark/skill_feed_bench/run_seeding.py \
        --test-jsonl-path benchmark/skill_feed_bench/data/SkillFeed/test.jsonl \
        --user-id skillfeed-benchmark \
        --clear-existing
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

# Add repo root to path before other imports
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import argparse  # noqa: E402
import asyncio  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

from dotenv import load_dotenv  # noqa: E402

from benchmark.skill_feed_bench.adapter import (  # noqa: E402
    DEFAULT_CORPUS_MODE,
    seed_skillfeed_corpus,
)
from memflow import MemFlow  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_TEST_JSONL = SCRIPT_DIR / "data" / "SkillFeed" / "test.jsonl"
DEFAULT_RESULTS_DIR = SCRIPT_DIR.parent.parent / "results"


def _load_env_file(env_path: str | None = None) -> None:
    path = Path(env_path or ".env")
    if path.exists():
        load_dotenv(dotenv_path=path, override=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Seed SkillFeed into MemFlow")
    parser.add_argument(
        "--test-jsonl-path",
        type=Path,
        default=DEFAULT_TEST_JSONL,
        help=f"Path to SkillFeed test.jsonl (default: {DEFAULT_TEST_JSONL})",
    )
    parser.add_argument(
        "--user-id",
        default="skillfeed-benchmark",
        help="Store user_id for the whole corpus (default: skillfeed-benchmark)",
    )
    parser.add_argument(
        "--corpus-mode",
        choices=("gt+hardneg", "gt"),
        default=DEFAULT_CORPUS_MODE,
        help="gt+hardneg (default, full discriminative corpus) or gt (smoke tests)",
    )
    parser.add_argument(
        "--clear-existing",
        action="store_true",
        help="Delete corpus-mode-matching stored skills before seeding",
    )
    parser.add_argument(
        "--sync", action="store_true", help="Use sequential sync seeding"
    )
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--max-workers", type=int, default=48)
    parser.add_argument(
        "--max-text-tokens",
        type=int,
        default=None,
        help="Truncate skill bodies to ~this many tokens before embedding "
        "(default: VECTOR_EMBEDDING_MAX_TOKENS env, else 8192)",
    )
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--results-filename", default=None)
    return parser.parse_args()


def main() -> None:
    _load_env_file(str(REPO_ROOT / ".env"))
    args = _parse_args()

    backend = os.environ.get("MEMFLOW_BACKEND", "qdrant").strip().lower()
    print("\n=== Starting SkillFeed Corpus Seeding ===")
    print(f"test.jsonl: {args.test_jsonl_path}")
    print(f"Store user ID: {args.user_id}  |  corpus mode: {args.corpus_mode}")
    print(f"Clear existing: {args.clear_existing}")

    memflow = MemFlow()

    start = time.perf_counter()
    corpus_stats = asyncio.run(
        seed_skillfeed_corpus(
            memflow=memflow,
            user_id=args.user_id,
            test_jsonl_path=args.test_jsonl_path,
            corpus_mode=args.corpus_mode,
            clear_existing=args.clear_existing,
            batch_size=args.batch_size,
            max_workers=args.max_workers,
            use_sync=args.sync,
            max_text_tokens=args.max_text_tokens,
        )
    )

    elapsed = time.perf_counter() - start
    payload = {
        "benchmark_name": "skill_feed_bench",
        "run_mode": "seeding",
        "system_name": "memflow_seed_skillfeed",
        "system_info": {
            "method": "memflow.add",
            "backend": backend,
            "user_id": args.user_id,
            "corpus_size": corpus_stats.active_corpus_size,
        },
        "settings": {
            "user_id": args.user_id,
            "test_jsonl_path": str(args.test_jsonl_path),
            "corpus_mode": args.corpus_mode,
            "clear_existing": args.clear_existing,
            "sync_mode": args.sync,
        },
        "corpus_stats": corpus_stats.to_dict(),
        "execution_time_seconds": elapsed,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    args.results_dir.mkdir(parents=True, exist_ok=True)
    if args.results_filename:
        name = args.results_filename
        name = name if name.endswith(".json") else f"{name}.json"
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        name = f"skillfeed_seeding_{stamp}.json"
    output_path = args.results_dir / name
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== SkillFeed Seeding Summary ===")
    print(
        f"Corpus records: {corpus_stats.num_records} "
        f"(mode={args.corpus_mode}, samples={corpus_stats.num_samples})"
    )
    print(
        f"Seeded: {corpus_stats.num_seeded} | Reused: {corpus_stats.num_reused} "
        f"| Deleted: {corpus_stats.num_deleted} "
        f"| Truncated: {corpus_stats.num_truncated}"
    )
    print(f"Execution time: {elapsed:.3f}s")
    print(f"\nSaved results: {output_path}")


if __name__ == "__main__":
    main()
