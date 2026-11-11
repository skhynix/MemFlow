# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Shared approximate input budgets for dense embedding requests."""

import re
from collections.abc import Iterator

import httpx

from memflow.bundles import positive_integer

# Application default, not a guarantee about arbitrary models or deployments.
DEFAULT_EMBEDDING_MAX_TOKENS = 32768


class EmbeddingInputTooLong(ValueError):
    """The embedding endpoint rejected an individual input's token length."""


def is_input_too_long(exc: Exception) -> bool:
    """Recognize explicit context errors, not arbitrary 400/413 responses."""
    if isinstance(exc, EmbeddingInputTooLong):
        return True
    if not isinstance(exc, httpx.HTTPStatusError):
        return False
    if exc.response.status_code not in {400, 413, 422}:
        return False
    try:
        body = exc.response.json()
    except ValueError:
        return False
    error = body.get("error", body) if isinstance(body, dict) else {}
    if not isinstance(error, dict):
        return False
    if error.get("code") == "context_length_exceeded":
        return True
    message = str(error.get("message", "")).lower()
    # TEI's OpenAI-compatible endpoint uses a flat message/code/type object.
    # Match the per-input token error, not its batch-size or character limits.
    if re.search(
        r"`inputs` must have less than [0-9]+ tokens\. given: [0-9]+", message
    ):
        return True
    return any(
        phrase in message
        for phrase in (
            "maximum context length",
            "exceeds the model's maximum context",
            "input is too long",
            "input length exceeds",
            "too many tokens in input",
        )
    )


def input_prefixes(text: str, max_tokens: int) -> Iterator[str]:
    """Yield initial prefix and up to three strictly smaller retry prefixes.

    Ratios are 4.0, 3.8, 3.6 and 3.4 characters/token. Scale short rejected
    inputs too: their true token counts can exceed this character estimate.
    Integer arithmetic keeps boundaries deterministic across every caller.
    """
    budget = positive_integer(max_tokens, "max_tokens")
    length = min(len(text), budget * 4)
    yield text[:length]
    for previous, current in ((40, 38), (38, 36), (36, 34)):
        if length <= 1:
            return
        length = min(budget * current // 10, length * current // previous, length - 1)
        yield text[: max(1, length)]
