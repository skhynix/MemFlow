---
name: add
description: Import a complete local skill root into MemFlow
argument-hint: "<path> [--user-id USER] [--trust-state STATE]"
disable-model-invocation: true
user-invocable: true
---

Use `mcp__plugin_memflow-local_memflow__add_skill` for the explicitly requested source.
Pass the path and any explicit user ID or trust selection as structured tool
arguments. Relative paths belong to the current session project. Preserve the
default trust state when the user did not select one; never infer trusted status.
This operation may create the configured collection and its payload indexes.
Report the returned skill ID, trust state, and warnings. Do not import additional
sources. If configuration is missing, direct the user to `/plugin configure`.

The source is the complete SKILL.md parent directory, including hidden and
binary files and empty directories. .git data is excluded. Symlinks, special
files and exceeded configured limits reject the entire import.
