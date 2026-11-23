#!/usr/bin/env python3
# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Seed the SkillFeed corpus into the shared benchmark collection.

The corpus is reconstructed from the eval file itself — every sample embeds
full skill bodies — so only ``test.jsonl`` is needed (install via
``benchmark/install_benchmark.py skill_feed_bench``).

Collection identity is computed by ``benchmark/preparation.py`` exactly as
``memflow-bench --suite skillfeed`` does, so this script seeds, repairs, and
reports on the same fingerprint-named collection the unified command uses.
Corpus records live under preparation's ``benchmark`` user, and documents
are stored whole — the shared ``VECTOR_EMBEDDING_MAX_TOKENS`` budget applies
inside the SDK like every other suite.

Usage:
    uv run benchmark/skill_feed_bench/run_seeding.py --corpus-mode gt+hardneg
    uv run benchmark/skill_feed_bench/run_seeding.py --corpus-mode gt --rebuild --yes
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
import dataclasses  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

from dotenv import load_dotenv  # noqa: E402

from benchmark import preparation  # noqa: E402
from benchmark.skill_feed_bench.adapter import DEFAULT_CORPUS_MODE  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = SCRIPT_DIR.parent.parent / "results"


def _load_env_file(env_path: str | None = None) -> None:
    path = Path(env_path or ".env")
    if path.exists():
        load_dotenv(dotenv_path=path, override=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Seed the shared SkillFeed benchmark collection "
        "(same fingerprint identity as memflow-bench --suite skillfeed)"
    )
    parser.add_argument(
        "--corpus-mode",
        choices=("gt+hardneg", "gt"),
        default=DEFAULT_CORPUS_MODE,
        help="gt+hardneg (default, full discriminative corpus) or gt (smoke tests); "
        "each mode has its own fingerprint-named collection",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Confirm deletion and rebuild the fingerprint-named collection",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Allow --rebuild deletion without prompting; required without a TTY",
    )
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--results-filename", default=None)
    return parser.parse_args()


def main() -> None:
    _load_env_file(str(REPO_ROOT / ".env"))
    args = _parse_args()
    if args.yes and not args.rebuild:
        raise SystemExit("--yes requires --rebuild")

    print("\n=== Starting SkillFeed Corpus Seeding ===")
    print(f"Corpus mode: {args.corpus_mode}  |  Rebuild: {args.rebuild}")

    start = time.perf_counter()
    dataset = dataclasses.replace(
        preparation.ensure_dataset(REPO_ROOT, "skillfeed"),
        corpus_mode=args.corpus_mode,
    )
    with preparation.prepared_benchmark(
        dataset, rebuild=args.rebuild, assume_yes=args.yes
    ) as prepared:
        elapsed = time.perf_counter() - start
        payload = {
            "benchmark_name": "skill_feed_bench",
            "run_mode": "seeding",
            "system_name": "memflow_seed_skillfeed",
            "system_info": {
                "method": "benchmark.preparation.prepared_benchmark",
                "backend": "qdrant",
                "user_id": preparation.USER_ID,
                "corpus_size": prepared.corpus_size,
            },
            "settings": {
                "corpus_mode": args.corpus_mode,
                "rebuild": args.rebuild,
                "collection_name": prepared.collection_name,
                "corpus_fingerprint": prepared.fingerprint,
                "test_jsonl_path": str(dataset.corpus_path),
                "env_snapshot": {
                    key: (None if key.endswith("_API_BASE") else os.environ.get(key))
                    for key in (
                        "VECTOR_EMBEDDING_MODEL",
                        "VECTOR_EMBEDDING_DIMENSIONS",
                        "VECTOR_EMBEDDING_MAX_TOKENS",
                    )
                },
            },
            "corpus_stats": {"corpus_size": prepared.corpus_size},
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
    print(f"Collection: {prepared.collection_name}")
    print(f"Corpus records: {prepared.corpus_size} (mode={args.corpus_mode})")
    print(f"Execution time: {elapsed:.3f}s")
    print(f"\nSaved results: {output_path}")


if __name__ == "__main__":
    main()
