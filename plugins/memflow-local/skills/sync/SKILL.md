---
name: sync
description: Synchronize an existing MemFlow skill
argument-hint: "<id-or-path>"
disable-model-invocation: true
user-invocable: true
---

Use `mcp__plugin_memflow-local_memflow__sync_skill` with the requested exact ID or
source path. Relative paths belong to the session project.
Retain the stored user, source, and trust state. Sync updates an
existing skill and never creates a collection or payload indexes. Report stale
sources and warnings without substituting another source or importing a new ID.

Sync compares the complete skill root, including resources, executable flags
and empty directories. Existing downloaded copies remain unchanged. A missing
source leaves the stored bundle available for read_skill.
