---
name: catalog
description: Inspect or explicitly control native Claude skill visibility locally
argument-hint: "[minimize|disable|restore] [--scope repository|directory]"
disable-model-invocation: true
user-invocable: true
---

Run the local helper through Bash; this operation does not use remote MCP.
The plugin root is `${CLAUDE_PLUGIN_ROOT}` and its data directory is
`${CLAUDE_PLUGIN_DATA}`. Safely quote each entire path as a separate argument,
escaping embedded single quotes. Do not evaluate path contents.

With no arguments run `sh <root>/scripts/plugin-runtime.sh catalog --profile remote --root <root>
--data <data> --catalog-mode status`. Mutation requires an explicitly requested
mode (`minimize`, `disable`, or `restore`) and scope (`repository` or `directory`).
Pass only those validated values with `--catalog-mode <mode> --scope <scope>`.
Reject any other arguments rather than appending raw input to shell text.

Repository scope affects the main checkout and linked worktrees; directory scope
is for non-Git projects. Show the absolute settings target and discovery roots.
Preserve conflicts and report unsupported layouts rather than guessing a target.
If the helper is unavailable, run `/memflow:status`; use `--repair` only when the
user explicitly requests repair. Remote MCP connectivity is not required.

Restore undoes only unchanged MemFlow-owned settings. Restore before uninstall,
or reinstall and restore from the journal retained under the settings root's
`.memflow/claude-catalog-state.json`. Never replace an entire settings file from
a snapshot. Plugin skills are outside these native-skill overrides.
