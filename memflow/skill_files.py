# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Process-owned, per-call skill downloads for the local stdio MCP server."""

from __future__ import annotations

import logging
import shutil
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

from memflow.bundles import validate_bundle
from memflow.models import SkillRecord

logger = logging.getLogger(__name__)


def restore_bundle(bundle: dict[str, Any], content: str, root: Path) -> None:
    """Restore validated bytes into a new caller-owned directory.

    The caller chooses the destination and its lifetime. Failed writes remove
    only the directory created by this call; an existing destination is rejected.
    No file from the bundle is executed.
    """
    decoded = validate_bundle(bundle, content)
    root.mkdir(mode=0o700)
    try:
        for directory in bundle["directories"]:
            (root / directory).mkdir(mode=0o700)
        for item in bundle["files"]:
            path = root / item["path"]
            with path.open("xb") as handle:
                handle.write(decoded[item["path"]])
            path.chmod(0o700 if item["executable"] else 0o600)
    except BaseException:
        shutil.rmtree(root)
        raise


class SkillDownloads:
    def __init__(self) -> None:
        self._roots: set[Path] = set()
        self._lock = threading.Lock()

    def restore(self, record: SkillRecord) -> Path:
        with self._lock:
            root = Path(tempfile.gettempdir()) / f"memflow-skill-{uuid.uuid4().hex}"
            restore_bundle(record.bundle, record.content, root)
            self._roots.add(root)
            return root

    def _remove(self, root: Path) -> None:
        try:
            shutil.rmtree(root)
        except FileNotFoundError:
            self._roots.discard(root)
        except OSError:
            logger.warning("Could not clean up a temporary skill download")
        else:
            self._roots.discard(root)

    def cleanup(self) -> None:
        # TODO: Reclaim directories left by forced termination or failed cleanup.
        with self._lock:
            for root in list(self._roots):
                self._remove(root)
