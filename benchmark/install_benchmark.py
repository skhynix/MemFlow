#!/usr/bin/env python3
# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Install benchmark dependencies.

Usage:
    uv run benchmark/install_benchmark.py skill_ret_bench [--force] [--commit-hash-skillret <hash>]
    uv run benchmark/install_benchmark.py skill_feed_bench [--force]
    uv run benchmark/install_benchmark.py all [--force] [--commit-hash-skillret <hash>]
"""

import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

SKILL_RET_BENCH_URL = "https://huggingface.co/datasets/ThakiCloud/SKILLRET"
SKILL_RET_BENCH_PATH = "benchmark/skill_ret_bench/data/SKILLRET"
SKILL_RET_QUERIES_JSONL = "data/queries/test.jsonl"
SKILL_RET_CORPUS_JSONL = "data/skills/test.jsonl"

SKILLFEED_REPO = "ggotlogg/SkillFeed"
SKILLFEED_OUT_DIR = "benchmark/skill_feed_bench/data/SkillFeed"
# One eval file carries everything: full skill bodies are embedded per sample
# (skill_body_is_full), so the 2.9 GB skills_indexed_full.jsonl stays remote.
SKILLFEED_TEST_JSONL = "test.jsonl"
# Real file is ~27 MB; a stub or truncated download (e.g. an HTML error page
# saved under the right name) must not pass as installed.
SKILLFEED_MIN_BYTES = 20_000_000


def run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    subprocess.run(cmd, check=True, cwd=cwd)


def install_skill_ret_bench(
    force: bool = False,
    commit_hash: str | None = None,
    *,
    project_root: Path | None = None,
    missing_only: bool = False,
) -> None:
    """Install SkillRet benchmark data from HuggingFace.

    Clones the SKILLRET dataset repository (requires git-lfs). Both the
    corpus (``data/skills/test.jsonl``) and query bank
    (``data/queries/test.jsonl``) are vendored as JSONL and need no
    conversion.
    """
    project_root = project_root or Path(__file__).resolve().parent.parent
    bench_path = project_root / SKILL_RET_BENCH_PATH

    if bench_path.exists():
        if force:
            print(f"Removing existing directory: {bench_path}")
            shutil.rmtree(bench_path)
        elif not missing_only:
            print("Directory exists, updating...")
            run_cmd(["git", "pull"], cwd=bench_path)

    if not bench_path.exists():
        print("Cloning HuggingFace dataset repository (requires git-lfs)...")
        run_cmd(["git", "clone", SKILL_RET_BENCH_URL, str(bench_path)])

    if commit_hash:
        print(f"Checking out commit {commit_hash}...")
        run_cmd(["git", "checkout", commit_hash], cwd=bench_path)

    if missing_only:
        missing = [
            name
            for name in (SKILL_RET_CORPUS_JSONL, SKILL_RET_QUERIES_JSONL)
            if not (bench_path / name).exists()
        ]
        if missing:
            run_cmd(["git", "checkout", "HEAD", "--", *missing], cwd=bench_path)
            run_cmd(
                ["git", "lfs", "pull", "--include", ",".join(missing)], cwd=bench_path
            )

    corpus_jsonl = bench_path / SKILL_RET_CORPUS_JSONL
    queries_jsonl = bench_path / SKILL_RET_QUERIES_JSONL
    for label, path in (("corpus", corpus_jsonl), ("queries", queries_jsonl)):
        if not path.exists():
            raise SystemExit(
                f"Expected {label} file not found at {path}. "
                "Ensure git-lfs is installed and the clone succeeded."
            )

    print("skill_ret_bench installed successfully")
    print(f"  corpus: {os.fspath(corpus_jsonl)}")
    print(f"  queries: {os.fspath(queries_jsonl)}")


def install_skill_feed_bench(force: bool = False) -> None:
    """Download the SkillFeed eval file (HuggingFace, MIT) via plain HTTPS.

    Only ``test.jsonl`` is fetched — it embeds the full body of every
    ground-truth and hard-negative skill, which is all the benchmark needs.
    No git-lfs and no ``huggingface_hub`` install required (same fallback
    strategy as skill_reason_bench's downloader, which this mirrors).
    """
    project_root = Path(__file__).resolve().parent.parent
    out_dir = project_root / SKILLFEED_OUT_DIR
    out_path = out_dir / SKILLFEED_TEST_JSONL

    if out_path.exists() and not force:
        size = out_path.stat().st_size
        if size >= SKILLFEED_MIN_BYTES:
            print(f"skill_feed_bench already installed: {out_path} ({size} bytes)")
            return
        print(
            f"Existing file looks truncated ({size} bytes < "
            f"{SKILLFEED_MIN_BYTES}); redownloading..."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{SKILLFEED_REPO}/resolve/main/{SKILLFEED_TEST_JSONL}"
    print(f"Downloading {url} ...")
    # Stream to a temp name; a failed download must never masquerade as an
    # installed dataset under the final filename.
    temp_path = out_path.with_suffix(".jsonl.part")
    try:
        urllib.request.urlretrieve(url, str(temp_path))
        size = temp_path.stat().st_size
        if size < SKILLFEED_MIN_BYTES:
            raise SystemExit(
                f"Downloaded file is only {size} bytes (expected ~27 MB); "
                f"the HF endpoint may have returned an error page. Delete "
                f"{out_path} and retry."
            )
        temp_path.replace(out_path)
    finally:
        temp_path.unlink(missing_ok=True)

    print("skill_feed_bench installed successfully")
    print(f"  test.jsonl: {os.fspath(out_path)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Install benchmark dependencies")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # skill_ret_bench
    p_skill_ret = subparsers.add_parser(
        "skill_ret_bench",
        help="Install SkillRet benchmark data from HuggingFace",
    )
    p_skill_ret.add_argument("--force", action="store_true", help="Force reinstall")
    p_skill_ret.add_argument(
        "--commit-hash-skillret", help="Install specific commit of SkillRet dataset"
    )

    # skill_feed_bench
    p_skill_feed = subparsers.add_parser(
        "skill_feed_bench",
        help="Download SkillFeed test.jsonl from HuggingFace (no git-lfs)",
    )
    p_skill_feed.add_argument("--force", action="store_true", help="Force reinstall")

    # all
    p2 = subparsers.add_parser("all", help="Install all benchmarks")
    p2.add_argument("--force", action="store_true", help="Force reinstall")
    p2.add_argument(
        "--commit-hash-skillret", help="Install specific commit of SkillRet dataset"
    )

    args = parser.parse_args()

    if args.command == "skill_ret_bench":
        install_skill_ret_bench(force=args.force, commit_hash=args.commit_hash_skillret)
    elif args.command == "skill_feed_bench":
        install_skill_feed_bench(force=args.force)
    elif args.command == "all":
        install_skill_ret_bench(force=args.force, commit_hash=args.commit_hash_skillret)
        install_skill_feed_bench(force=args.force)

    return 0


if __name__ == "__main__":
    sys.exit(main())
