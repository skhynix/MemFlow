---
name: status
description: Diagnose the MemFlow runtime and service connections
argument-hint: "[--repair]"
disable-model-invocation: true
user-invocable: true
---

Always run the independent launcher diagnostic, even when MCP is unavailable.
The installed plugin root is `${CLAUDE_PLUGIN_ROOT}` and its data directory is
`${CLAUDE_PLUGIN_DATA}`. Pass these literal paths as separate, safely shell-quoted
arguments to `sh <root>/scripts/plugin-runtime.sh diagnose --profile local --root <root> --data
<data>`. Bash tool calls do not inherit the plugin environment. Quote each entire
path, escaping any embedded single quote; never evaluate path contents or append
raw user arguments to shell text.

Only an explicit `--repair` request permits calling the launcher with `ensure`
instead of `diagnose`, retaining `--profile local`. The saved installation certificate option is
`${user_config.install_system_certs}`. An empty or unresolved placeholder means
this optional field has no saved value; use its default `false`. Otherwise
accept only the literal `true` or `false`. For repair, pass the selected value
as a separate `--system-certs <value>` argument. Reject any other value and ask
the user to configure MemFlow through `/plugin configure` and reload the skill.
Do not read credential files or forward shell `UV_*` settings as the saved choice.

Repair retries incomplete runtime preparation, takes up to
600 seconds, and never edits connection settings or collections. Reject other
arguments. Do not read Claude credential files or display configuration values.

If available, call `mcp__plugin_memflow-local_memflow__status` and append its live health
report. Otherwise report service health as unknown. Runtime ready does not mean
MCP connected. When the runtime is ready but MCP is disconnected, use `/mcp` to
reconnect MemFlow; do not recommend repair. Claude can retain a failed connection
across restarts, so restarting alone is not a reliable recovery step.
Automatic preparation may still be running on first startup. Wait for it to
finish before recommending repair for a failed or interrupted installation.
Missing connection settings are configured through `/plugin configure`.
