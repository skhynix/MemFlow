# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Read-only health probes and schema-aware plugin operations."""

from __future__ import annotations

import logging
import math
from contextlib import closing
from typing import Any

import httpx
from qdrant_client import QdrantClient

from memflow.bundles import BundleLimits
from memflow.embedding_limits import EmbeddingInputTooLong, is_input_too_long
from memflow.manager import HybridSearchConfig, MemFlow
from memflow.plugin_config import PluginSettings
from memflow.plugin_sparse import get_model
from memflow.store import QdrantStore, VectorStore

SERVICE_TIMEOUT = 5.0


def configure_plugin_logging() -> None:
    """Keep transport URLs and headers out of private plugin diagnostics."""
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.CRITICAL + 1)


class ServiceError(RuntimeError):
    """Sanitized service failure safe for hook and MCP output."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _service_error(service: str, exc: Exception) -> ServiceError:
    status = getattr(exc, "status_code", None)
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
    if status in {401, 403}:
        return ServiceError("authentication_failed", f"{service} rejected credentials.")
    # Qdrant wraps transport exceptions without exposing a common timeout class.
    cause = getattr(exc, "source", None)
    if isinstance(exc, (httpx.TimeoutException, TimeoutError)) or isinstance(
        cause, (httpx.TimeoutException, TimeoutError)
    ):
        return ServiceError("timeout", f"{service} request timed out.")
    return ServiceError("unavailable", f"{service} request failed.")


def strict_embedding(settings: PluginSettings, text: str) -> list[float]:
    """Make one bounded request, validate finite output, then reduce dimensions."""
    return _embedding_result(settings, text)[0]


def _embedding_result(settings: PluginSettings, text: str) -> tuple[list[float], int]:
    """Return the validated vector and its original size from the same request."""
    headers = {}
    if settings.embedding_api_key:
        headers["Authorization"] = f"Bearer {settings.embedding_api_key}"
    try:
        with httpx.Client(timeout=SERVICE_TIMEOUT, trust_env=False) as client:
            response = client.post(
                settings.embedding_base_url + "/embeddings",
                headers=headers,
                json={
                    "model": settings.embedding_model,
                    "input": text,
                    "encoding_format": "float",
                },
            )
            response.raise_for_status()
            vector = response.json()["data"][0]["embedding"]
        if (
            not isinstance(vector, list)
            or len(vector) < settings.embedding_dimensions
            or any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                for v in vector
            )
        ):
            raise ValueError
        source_dimensions = len(vector)
        vector = VectorStore._truncate_dim(vector, settings.embedding_dimensions)
        if not any(vector) or not all(math.isfinite(v) for v in vector):
            raise ValueError
        return vector, source_dimensions
    except (httpx.HTTPError, OSError) as exc:
        if is_input_too_long(exc):
            raise EmbeddingInputTooLong(
                "Embedding input exceeds the token limit."
            ) from None
        raise _service_error("Embedding", exc) from None
    except (KeyError, IndexError, TypeError, ValueError, OverflowError):
        raise ServiceError(
            "invalid_embedding", "Embedding response has an invalid vector."
        ) from None


def collection_health(settings: PluginSettings) -> dict[str, Any]:
    """Inspect collection metadata without constructing a provisioning store."""
    return _inspect_collection(settings)[0]


def _inspect_collection(settings: PluginSettings) -> tuple[dict[str, Any], Any]:
    try:
        with closing(
            QdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key or None,
                timeout=SERVICE_TIMEOUT,
                check_compatibility=False,
            )
        ) as client:
            if not client.collection_exists(settings.qdrant_collection):
                return {"state": "missing", "readable": True, "writable": True}, None
            info = client.get_collection(settings.qdrant_collection)
        return _schema_health(settings, info), info
    except Exception as exc:
        raise _service_error("Qdrant", exc) from None


def _schema_health(settings: PluginSettings, info: Any) -> dict[str, Any]:
    params = info.config.params
    vectors = params.vectors
    dense = vectors.get("dense") if isinstance(vectors, dict) else vectors
    if (
        dense is None
        or dense.size != settings.embedding_dimensions
        or dense.distance != "Cosine"
    ):
        return {"state": "incompatible_schema", "readable": False, "writable": False}
    sparse = params.sparse_vectors or {}
    hybrid = (
        isinstance(vectors, dict)
        and dense.multivector_config is None
        and "sparse" in sparse
        and sparse["sparse"].modifier == "idf"
    )
    if settings.search_mode == "hybrid" and not hybrid:
        return {"state": "hybrid_schema_required", "readable": False, "writable": False}
    writable = (not isinstance(vectors, dict) or set(vectors) == {"dense"}) and (
        not sparse or (hybrid and set(sparse) == {"sparse"})
    )
    return {
        "state": "ready" if writable else "read_only_schema",
        "readable": True,
        "writable": writable,
        "search_mode": settings.search_mode,
        "storage_mode": "hybrid" if hybrid else "dense",
    }


def _require_schema(health: dict[str, Any], *, write: bool) -> None:
    if health["state"] == "hybrid_schema_required":
        raise ServiceError(
            health["state"],
            "Hybrid search requires named dense and IDF sparse vectors. "
            "Select dense mode or use a compatible hybrid collection.",
        )
    if not health["readable"]:
        raise ServiceError(
            health["state"],
            "Collection schema is incompatible with the selected search mode.",
        )
    if write and not health["writable"]:
        raise ServiceError(
            "read_only_schema",
            "Add/sync requires a compatible dense or BM25 hybrid collection.",
        )


def service_status(settings: PluginSettings) -> dict[str, Any]:
    report: dict[str, Any] = {
        "configuration": "valid",
        "search_mode": settings.search_mode,
    }
    try:
        report["qdrant"] = collection_health(settings)
    except ServiceError as exc:
        report["qdrant"] = {"state": exc.code, "message": str(exc)}
    try:
        vector, source_dimensions = _embedding_result(
            settings, "MemFlow connection diagnostic"
        )
        report["embedding"] = {
            "state": "ready",
            "dimensions": len(vector),
            "source_dimensions": source_dimensions,
            "dimension_reduction_applied": source_dimensions > len(vector),
        }
    except EmbeddingInputTooLong:
        report["embedding"] = {
            "state": "input_too_long",
            "message": "Embedding endpoint rejected the diagnostic input length.",
        }
    except ServiceError as exc:
        report["embedding"] = {"state": exc.code, "message": str(exc)}
    return report


class _PluginStore(QdrantStore):
    """Use strict embedding requests for synchronous plugin operations.

    Inherited async methods retain SDK request and validation behavior; they
    do not apply this adapter's strict embedding request policy.
    """

    def __init__(
        self, settings: PluginSettings, *, provision: bool, collection_info: Any
    ):
        self._settings = settings
        self._collection_info = collection_info
        super().__init__(
            base_url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            collection_name=settings.qdrant_collection,
            index_type="hnsw",
            distance="Cosine",
            hnsw_m=16,
            hnsw_ef_construct=100,
            emb_model=settings.embedding_model,
            emb_api_base=settings.embedding_base_url,
            emb_api_key=settings.embedding_api_key,
            emb_dim=settings.embedding_dimensions,
            query_instruction="",
            emb_max_tokens=settings.embedding_max_tokens,
            provision=provision,
            create_with_sparse=settings.search_mode == "hybrid",
            strict_embedding=True,
            max_request_bytes=settings.qdrant_max_request_bytes,
        )

    def _get_collection_info(self) -> Any:
        # Reads and sync adopt the schema already checked by the service probe.
        # Add retains a fresh check before provisioning collections or indexes.
        if self._provision:
            info = super()._get_collection_info()
            if info is None:
                if self._settings.search_mode == "hybrid":
                    self._get_sparse_model()
                return None
            health = _schema_health(self._settings, info)
            _require_schema(health, write=True)
            if health["storage_mode"] == "hybrid":
                self._get_sparse_model()
            return info
        return self._collection_info

    def _get_sparse_model(self) -> Any:
        return get_model()

    def _embed_chunk(self, chunk: str, config: dict) -> list[float]:
        return strict_embedding(self._settings, chunk)


def create_plugin_manager(
    settings: PluginSettings, *, operation: str = "read"
) -> MemFlow | None:
    """Only explicit add provisions; missing read collections have no records."""
    if operation not in {"read", "add", "sync"}:
        raise ValueError("Unknown plugin operation")
    health, info = _inspect_collection(settings)
    _require_schema(health, write=operation != "read")
    if operation != "read":
        if operation == "sync" and health["state"] == "missing":
            raise ServiceError("missing", "Sync requires an existing skill collection.")
        strict_embedding(settings, "MemFlow connection diagnostic")
    elif health["state"] == "missing":
        return None
    try:
        store = _PluginStore(
            settings, provision=operation == "add", collection_info=info
        )
        return MemFlow(
            store=store,
            use_env=False,
            hybrid_search=settings.search_mode == "hybrid",
            hybrid_config=HybridSearchConfig(),
            rerank=False,
            bundle_limits=BundleLimits(
                settings.skill_max_bytes, settings.skill_max_files
            ),
        )
    except Exception as exc:
        # QdrantStore wraps errors from its fresh pre-provisioning schema probe.
        if isinstance(exc.__cause__, ServiceError):
            raise exc.__cause__ from None
        raise ServiceError(
            "unavailable", "MemFlow skill store is unavailable."
        ) from None
