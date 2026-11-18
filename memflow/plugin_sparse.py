# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Prepare the fixed English Qdrant/bm25 tokenizer for offline plugin use."""

from __future__ import annotations

import hashlib
import os
import ssl
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx

MODEL = "Qdrant/bm25"
REVISION = "22b8d2af71a76161e18dd432d2cee0eefa66e412"
STOPWORDS_SHA256 = "019f104ba2ed07436d05f9cdd3383034ad66014edc27fc651f837e1a038b6451"


def resource_dir() -> Path:
    return Path(sys.prefix) / "share" / "memflow" / "bm25"


def _valid(path: Path) -> bool:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest() == STOPWORDS_SHA256
    except FileNotFoundError:
        return False


@lru_cache(maxsize=1)
def _load(directory: Path) -> Any:
    from fastembed import SparseTextEmbedding

    return SparseTextEmbedding(
        model_name=MODEL,
        cache_dir=str(directory),
        specific_model_path=str(directory),
        local_files_only=True,
    )


def get_model() -> Any:
    """Load only the prepared files. FastEmbed otherwise tolerates missing stopwords."""
    directory = resource_dir()
    if not _valid(directory / "english.txt"):
        raise RuntimeError(
            "BM25 stopwords are missing or damaged. Check runtime readiness."
        )
    return _load(directory)


def prepare_model() -> None:
    """Acquire verified stopwords during runtime publication or server startup."""
    import fcntl

    directory = resource_dir()
    path = directory / "english.txt"
    try:
        if not _valid(path):
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / ".prepare.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not _valid(path):
                    _download(path)
        get_model()
    except Exception:
        raise RuntimeError(
            "BM25 preparation failed. Check the hybrid installation, runtime directory "
            "permissions and TLS access to huggingface.co."
        ) from None


def _download(path: Path) -> None:
    verify = (
        ssl.create_default_context() if os.getenv("UV_SYSTEM_CERTS") == "true" else True
    )
    response = httpx.get(
        f"https://huggingface.co/{MODEL}/resolve/{REVISION}/english.txt",
        verify=verify,
        follow_redirects=True,
        timeout=30,
    )
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != STOPWORDS_SHA256:
        raise ValueError("BM25 stopwords checksum mismatch")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(response.content)
            handle.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    prepare_model()
