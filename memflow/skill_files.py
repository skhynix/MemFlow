# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Process-owned, per-call skill downloads for the local stdio MCP server."""

from __future__ import annotations

import logging
import shutil
import tempfile
import threading
from pathlib import Path

from memflow.bundles import validate_bundle
from memflow.models import SkillRecord

logger = logging.getLogger(__name__)


class SkillDownloads:
    def __init__(self) -> None:
        self._roots: set[Path] = set()
        self._lock = threading.Lock()

    def restore(self, record: SkillRecord) -> Path:
        decoded = validate_bundle(record.bundle, record.content)
        with self._lock:
            # TODO: Consider same-session reuse only after defining freshness,
            # local modification handling, and a compatible lifetime contract.
            root = Path(tempfile.mkdtemp(prefix="memflow-skill-"))
            self._roots.add(root)
            try:
                for directory in record.bundle["directories"]:
                    (root / directory).mkdir(mode=0o700)
                for item in record.bundle["files"]:
                    path = root / item["path"]
                    with path.open("xb") as handle:
                        handle.write(decoded[item["path"]])
                    path.chmod(0o700 if item["executable"] else 0o600)
            except BaseException:
                self._remove(root)
                raise
            # TODO: Consider cross-session sharing only after defining isolation
            # from local file modifications and concurrent-use lifetimes.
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
