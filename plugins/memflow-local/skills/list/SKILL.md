---
name: list
description: List stored MemFlow skills
argument-hint: "[--user-id USER] [--trust-state STATE]"
disable-model-invocation: true
user-invocable: true
---

Use `mcp__plugin_memflow-local_memflow__list_skills` with the requested user and trust
filters. Present IDs, names, trust states, and source paths. This is a read-only
operation. An absent collection is a valid pre-import state; do not initialize it.
