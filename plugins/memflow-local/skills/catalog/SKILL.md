---
name: catalog
description: Inspect or explicitly control native Claude skill visibility
argument-hint: "[minimize|disable|restore] [--scope repository|directory]"
disable-model-invocation: true
user-invocable: true
---

With no mode, call `mcp__plugin_memflow-local_memflow__catalog_status` only. Mutation
requires an explicitly requested mode and scope. Use `catalog_apply` for minimize
or disable, and `catalog_restore` for restore, on the same MemFlow MCP server.
Repository scope affects the main checkout and linked worktrees; directory scope
is for non-Git projects. Show the absolute settings target and discovery roots.
Preserve conflicts and report unsupported layouts rather than guessing a target.

Restore undoes only unchanged MemFlow-owned settings. Restore before uninstall,
or reinstall and restore from the journal retained under the settings root's
`.memflow/claude-catalog-state.json`. Never replace an entire settings file from
a snapshot. Plugin skills are outside these native-skill overrides.
