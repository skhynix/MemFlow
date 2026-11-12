---
name: list
description: List shared skill metadata from the central MemFlow service
disable-model-invocation: true
user-invocable: true
---

Call `mcp__plugin_memflow_memflow__list_skills` without arguments. This remote
command lists the shared collection and does not support user or trust filters.
If arguments are supplied, explain that they are unsupported before listing;
do not present the shared results as a filtered list.

Present the exact skill ID, name, trust mode and governance metadata. The service
does not return source paths, skill bodies, or supporting files in this list.
Do not call `read_skill`, register skills, or change native catalog settings as
part of listing. If MCP is unavailable, use `/memflow:status` to distinguish
service connectivity from local helper readiness.
