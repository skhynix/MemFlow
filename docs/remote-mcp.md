# Central MemFlow service and Claude plugins

MemFlow 0.3.0 provides the `memflow` and `memflow-local` Claude plugins.
The `memflow` plugin connects directly to a central Streamable HTTP MCP service.
The service owns retrieval and backend configuration. Ordinary users configure
one service URL, an optional runtime-installation certificate setting, and optional
local debug logging.
`memflow-local` keeps the stdio implementation, including explicit registration
and synchronization. Enable only one plugin in a Claude execution.

## Start the service

Install the repository's pinned uv version, prepare dependencies, and copy the
[example configuration](../examples/remote-server.json) to an operator-controlled
file. Set the existing Qdrant URL, collection, embedding endpoint, model and
vector dimensions. Then run:

```sh
uv sync --locked --no-dev --extra hybrid
uv run --locked --no-dev --extra hybrid python -m memflow.remote_server --config /path/to/remote-server.json
```

Before listening, the server loads FastEmbed and verifies the fixed English
stopwords for `Qdrant/bm25` under `<venv>/share/memflow/bm25`. Initial preparation
needs write access there and HTTPS access to `huggingface.co`. Set
`UV_SYSTEM_CERTS=true` to trust the system certificate roots for this download.
Both plugin profiles prepare the same resources with the saved installation
certificate setting. Warm startup reuses verified files. Searches load the model
offline. Dependency and resource preparation applies to dense mode as well.

The default listen address is `127.0.0.1:8000`. `/mcp` serves MCP and `/bundles`
serves complete stored bundle JSON. Use a trusted internal network or a reverse
proxy to expose the service. Configure `host`, `port`, `allowed_hosts` and
`allowed_origins` for that deployment. Host allowlists include the request's port;
use `memflow.example.internal:*` for arbitrary ports and a bare hostname for the
default HTTP or HTTPS port. Both routes enforce these allowlists.

There is no application authentication, per-user authorization, or tenant
isolation. All connected members can retrieve the shared collection. Network
access and HTTPS termination belong to the operator. Do not expose this service
to untrusted clients. If a proxy supplies a path prefix such as `/memflow`, it
must strip that prefix before forwarding both `/memflow/mcp` and
`/memflow/bundles`. Users configure the same prefixed base URL for both routes.

Backend credentials, when needed, are `qdrant_api_key` and `embedding_api_key`
inside `backend`. Keep the config file private. The service reads its explicit
JSON configuration; it does not load project `.env` files or inspect client
paths. `cwd` received with a prompt is only optional query text.

Set `backend.search_mode` to `dense` (default) or `hybrid` in the server JSON.
This setting applies to all remote clients. Both modes use the compact catalog
renderer with reranking disabled. `retrieval` sets `candidate_k`, `top_k`, `min_score` and
`include_cwd_in_query`. The defaults return up to 3 skills from 20 candidates,
with a minimum score of 0.2. Hybrid fusion scores are relative to the top fused
score for each query. Dense retrieval, including a query with no BM25 terms,
uses cosine similarity. `rendering` sets `max_chars`, `hard_max_chars` and
`max_chars_per_skill`. It searches without a user filter. A retrieval error or
response deadline returns an empty hook result so the user's turn continues.

`retrieval_timeout_seconds` defaults to 2; other response deadlines default to
10 through `request_timeout_seconds`. Synchronous backend work runs outside the
HTTP event loop. A response timeout stops waiting for that operation; its worker
keeps its capacity slot until its backend work and client cleanup finish.
`max_backend_workers` defaults to 40 and limits concurrent backend operations
per service process across all tools and bundle downloads. At capacity, new
operations fail without accessing the backend; retrieval returns an empty
catalog so the user's turn continues. Capacity rejections give read and list
callers a busy message with retry guidance. Status reports `state: "busy"`, and
bundle downloads return HTTP 503 with `code: "busy"`. These responses describe
service saturation without claiming that its backend is unhealthy. Backend
failures and response timeouts retain the unavailable responses. The backend
adapter retains bounded connection requests. Choose retrieval deadlines below
the remote plugin's 5-second search-hook budget.

Startup, retrieval, listing, status and reads never provision collections or
register skills. A missing collection is an empty read result. Populate the
collection explicitly with `memflow-local` or the Python API before expecting
search results. The HTTP service exposes only `retrieve_context`, `read_skill`,
`list_skills` and `status`. Registration, uploads, sync and native catalog
operations are not remote service APIs.

Changing the embedding model requires an appropriate new collection and explicit
re-import, even if dimensions match. Dense reads support unnamed vectors or the
named `dense` vector. Hybrid retrieval requires a named cosine `dense` vector of the configured size
and an IDF-modified `sparse` vector. A local writer updates both on a compatible
hybrid collection even when it searches in dense mode.

## Install one plugin

Install uv 0.12.24 and Claude Code 2.1.220 or later. In Claude's prompt:

```text
/plugin marketplace add skhynix/MemFlow
/plugin install memflow@memflow-plugins
/plugin configure
```

Select `memflow` and set `service_url` to the service base URL, for example
`https://memflow.example.internal`. Omit a trailing slash, credentials, query
parameters and fragments. The plugin appends `/mcp`; its helper uses `/bundles`
on the same base. The remote user does not configure Qdrant, an embedding model,
collection settings, or a project retrieval file.

For local stdio usage, select `memflow-local@memflow-plugins` instead, and configure
its Qdrant and embedding fields. Commands use `/memflow-local:status`,
`/memflow-local:add`, `/memflow-local:sync`, `/memflow-local:list` and
`/memflow-local:catalog`.

Users of the original local `memflow` 0.1.0 plugin should remove that installation
and install `memflow-local@memflow-plugins` 0.3.0 to retain direct Qdrant access.
Configure its Qdrant and embedding settings through `/plugin configure`.
For central service access, select `memflow` 0.3.0 and configure `service_url`.
Existing plugin settings are not migrated automatically.

Both profiles prepare a private Python 3.12 runtime. Remote startup and resume
prepare the helper before normal skill use; a read hook never installs it.
Preparation can take up to 600 seconds. `install_system_certs` opts runtime
downloads into system certificate roots without disabling TLS verification. It
does not change service TLS settings. Supported platforms remain Linux
x86_64/arm64 and macOS arm64. Windows hosts use Linux inside WSL; Intel macOS is
unsupported.

Both marketplace entries use the repository root as their source. Shared Python
code, the dependency lock and runtime scripts are maintained once. Each entry
owns its configuration and inline hooks and explicitly selects its MCP file and
management skills under `plugins/<name>`. The launcher requires `--profile remote`
or `--profile local`; the host keeps each plugin's cache and data separate.

Keep the root free of `.claude-plugin/plugin.json` and default component paths
such as `.mcp.json`, `hooks/hooks.json` and `skills/`: those would override or add
to both entry definitions. Profile directories contain only their MCP definition
and management skills. Do not copy Python source or dependency files into them.

After changing runtime inputs, regenerate and validate the shared identity:

```sh
uv run python scripts/plugin-bootstrap.py identity --root . > plugin-runtime-id.txt
uv run python scripts/plugin-bootstrap.py check-identity --root .
uv run pytest -q tests/test_plugin_package.py tests/test_plugin_runtime.py
```

For development, register the checkout as a local marketplace in an isolated
Claude configuration, then install the selected entry. For example, from the
repository root:

```sh
CLAUDE_CONFIG_DIR=/tmp/memflow-dev claude plugin marketplace add .
CLAUDE_CONFIG_DIR=/tmp/memflow-dev claude plugin install memflow@memflow-plugins
CLAUDE_CONFIG_DIR=/tmp/memflow-dev claude
```

Configure its service URL through `/plugin configure`. Use a fresh temporary
configuration directory when testing an independent installation. Loading the
root with `--plugin-dir` does not select the entry's settings or hooks. A local
marketplace can load in place; the host verification script separately checks
Git installation into independent caches.

The installed cache can include repository tests and documentation. Both profiles
install the full MemFlow Python dependency set. Selective distribution files and
remote-only dependencies are separate packaging choices.

## Local debug logs

Both plugins expose **Record local debug logs** (`debug`) in `/plugin configure`,
defaulting to off. Enable it for the selected plugin and start a fresh session.
The option is read from Claude's `CLAUDE_PLUGIN_OPTION_DEBUG` hook transport;
only `true` enables it. No server debug setting or backend connection is needed
to observe a `read_skill` invocation.

Logs contain full prompts, host session and prompt IDs, the exact emitted
`retrieved_skills_catalog_v1` text, emitted skill IDs/names/order/scores, and
`PreToolUse` read requests. The analyzer labels fused scores as hybrid retrieval
scores. A query with no BM25 terms is labeled as dense cosine similarity even
in hybrid mode. Local observations happen after rendering limits and session
dedupe. Inline `selected_skills_xml_v1` keeps its normal model output but logs
only a `catalog_unavailable` marker, never its body-bearing text.

Once the Python observer is running, a failed local prompt audit write records
`catalog_unavailable` with reason `audit_write_failed`. This is the ordinary
audit log that gates local context output, separate from best-effort debug
logging. Other caught local hook failures and remote configuration, transport
or retrieval failures use reason `retrieval_failed`, without exception details.
A successful retrieval that emits nothing records an empty `catalog`.
With debug enabled, server-side retrieval failures use a sanitized MCP error so
the helper can retain this distinction while forwarding no context to Claude.

Files live under `$XDG_STATE_HOME/memflow/debug` when `XDG_STATE_HOME` is absolute
and nonempty, otherwise `~/.local/state/memflow/debug`. The directory is private
(`0700`), each session file is private (`0600`), and filenames hash the original
session ID. Logs persist across resume, clear, compaction and exit until you
manually delete them. They are not uploaded, rotated or automatically expired.
This debug log is separate from the ordinary privacy-preserving hook audit.

Run the standard-library-only analyzer from either installed plugin's root
(the plugin installation path is shown by Claude's plugin management), or from
a source checkout:

```sh
uv run scripts/analyze-debug-log.py
uv run scripts/analyze-debug-log.py /path/to/session.jsonl
```

The report groups observations by host session and prompt ID. A later read may
mark every earlier matching exposure from the same plugin and source; the marker
names the actual invocation prompt and preserves subagent and tool-call IDs.
This is temporal association, not evidence that a recommendation caused the
call. Missing/unknown prompt IDs remain unattributed, and calls without a
preceding catalog remain visible. Empty catalogs, unsupported rendering and
missing/incomplete observations are shown separately. The analyzer skips damaged
records, removes duplicate observations and escapes terminal controls without
changing log files.
If one host prompt ID has conflicting prompt texts in the same session, the
report preserves the observations in an ambiguous group. Catalogs and calls
using that ID are not attributed to a particular prompt or linked to exposures.
Identical observations from both plugins still share one host prompt group.
Capture timestamps do not distinguish a retry from a new submission, and reuse
of both the ID and text cannot be detected from these records alone.
When a catalog's source identity is unknown, the report says
`unknown source; linking skipped`. Unknown sources are not treated as equal, and
read requests remain visible without being linked to those catalog entries.

A recorded call means the request reached `PreToolUse`, regardless of later
permission denial or execution failure. Neither successful completion nor actual
skill use is inferred. Bodies, tool responses, restoration outcomes and
credentials are excluded. An emitted catalog does not prove the host delivered
it to the model; another hook or interruption may prevent delivery. Logging is
best effort: an unavailable runtime, an interrupted hook or a write failure can
omit prompt, catalog and call records. A completely unrecorded prompt does not
appear in the report, even as a missing observation. A missing catalog record
does not prove retrieval was empty, and `no call observed` means only that the
available records contain no matching observed call, not that no call occurred.

Upgrade remote servers and plugins to 0.3.0 together. The 0.2.0 native hook
response is incompatible with the 0.3.0 command helper. `retrieve_context(prompt,
cwd="", include_scores=False)` returns one MCP text JSON envelope containing
`hook_output`, plus emitted `skills` metadata only when requested. In hybrid
mode each row's `score_kind` is `hybrid_retrieval_score` for RRF fusion or
`dense_cosine_similarity` when the query has no BM25 terms. Dense mode omits
the field. Update the helper and analyzer together with the server. The helper
uses its local debug setting for `include_scores` and never forwards scores to
Claude. Invalid optional metadata preserves valid context and is marked
incomplete. The helper performs MCP initialization and one typed tool request,
without tool discovery, retries or old-server fallbacks.

One five-second deadline covers connection, initialization, retrieval and
transport shutdown inside the ten-second command hook. Unavailable runtime or
timeout skips catalog injection with a diagnostic; conversation can continue.
Expired work cannot emit late context or append a response. Logging failures also
leave computed context and lifecycle behavior intact. With debug off, the read
observer exits before runtime readiness checks or Python startup.
Remote prompt retrieval starts a helper and a bounded worker, including MCP
initialization, on every prompt even with debug off. It requires a prepared local
runtime and has process-start and connection overhead; the deterministic host
fixture does not measure the added latency relative to a native MCP hook.

## Skill selection and local files

1. The `UserPromptSubmit` command helper makes one `retrieve_context` request
   over HTTP MCP and forwards only its catalog to Claude. Bodies and bundles are
   absent from this catalog and from `list_skills`. This path requires a ready
   local runtime even when debug is off.
2. Claude selects an exact ID and calls
   `mcp__plugin_memflow_memflow__read_skill`.
3. The raw result says `requires_local_restore`. It contains download metadata,
   not a usable local path. The matching synchronous command hook downloads and
   validates the stored bundle, then restores it in a fresh owned directory.
4. The hook replaces the model-visible result with `id`, `name`, `content`,
   `trust_mode`, `skill_root` and `bundle_digest`. `content` is the complete stored
   `SKILL.md`; `skill_root` is an absolute path on the client machine.
5. Claude reads supporting files with native Read and executes scripts only
   through a separate permitted tool call. Restoration never executes code.

Hidden files, binary bytes, executable flags and empty directories are preserved.
A new read always creates a new directory. Modified local files are not reused or
uploaded. The helper limits a download to 64 MiB of decoded HTTP response bytes,
uses a 10-second transfer deadline and a 20-second restoration budget inside the
30-second command hook. A daemon transfer thread keeps DNS, response headers and
trailers within the caller's wait budget even when no body bytes arrive. A timeout
returns failure without restoring files, and the one-shot helper exits without
waiting for the transfer thread. It rejects redirects and server-selected
external URLs.
A changed bundle between read and download requires a new read rather than
combining different versions. Missing, blocked, corrupt or bundle-less records
never produce a ready path.

Parallel reads in one execution serialize bundle validation, file writes and
history updates. Lock waiting uses the time remaining in the same 20-second
budget, including time already spent downloading. If that wait expires, the
hook returns `local_restore_failed` with `failure_reason: "lock_timeout"` and
retry guidance; prior files and history remain intact. Exit cleanup has a
separate 1-second lock wait within its 10-second host hook limit.

| Event | Files | Local history |
| --- | --- | --- |
| Successful restoration | New directory | Record ID, name and timestamp |
| Compaction | Retain | Bounded reread guidance for historical IDs |
| Clear | Retain before and after clear | Reset the old conversation's history |
| Normal exit | Delete this execution's directories | Keep metadata for resume |
| Resume | Read relevant skills again | Explain expired paths and list historical IDs |

Remote state lives under `CLAUDE_PLUGIN_DATA`, separately from the central
service. Execution ownership uses Claude's `CLAUDE_PID` plus process-start
identity, independently of the changing conversation `session_id`. Concurrent
Claude executions do not delete each other's directories. Resume guidance does
not download historical skills or count as a reread, and must not replay
completed work. Save lasting outputs in your project, outside restored roots.

A restoration record proves local restoration succeeded, not that the model
received or used its output. If a hook times out, the original pending response
can remain visible. Do not treat it as a completed read. Forced termination,
missed exit hooks and cleanup failures can leave files; automatic reclamation
and cross-session caching are deferred.

## Diagnostics and explicit native catalog controls

`/memflow:list` lists shared metadata without user or trust filters.
`/memflow:status` always diagnoses the local runtime, then asks the remote service
for health if MCP is connected. Runtime readiness and MCP connectivity are
separate states. `/memflow:status --repair` explicitly retries an incomplete
runtime installation; it does not change remote settings or stored skills.

| Symptom | Recovery |
| --- | --- |
| Local helper unavailable | Wait for startup preparation; after a failed installation run `/memflow:status --repair` |
| Runtime ready, MCP disconnected | Check the configured base URL and reconnect in `/mcp` |
| Backend unavailable | Operator checks Qdrant, embedding service and central configuration |
| Service busy | Retry later; ongoing backend operations still occupy the service's capacity |
| Local restoration lock timeout | Retry `read_skill` after the other local restoration finishes |
| No catalog for a prompt | Continue the task; check service health and central retrieval policy |
| Missing or bundle-less skill | Operator explicitly re-registers the source |
| Blocked skill | Respect stored governance; restoration cannot bypass it |
| Failed or timed-out restoration | Diagnose helper and service, then retry `read_skill`; do not use a pending path |
| Damaged published runtime | Close affected sessions and reinstall the selected plugin |

`/memflow:catalog` inspects native skill visibility using local code even if MCP
is disconnected. Changes require an explicit mode and scope, such as:

```text
/memflow:catalog minimize --scope repository
/memflow:catalog restore --scope repository
```

Use directory scope only for a non-Git project. The existing per-key restoration
journal preserves unrelated user edits and survives plugin removal. Restore
before uninstall, or reinstall and restore afterward. See the README's native
catalog section for shared-worktree behavior and recovery details.

## Validation

Deterministic tests and installation checks:

```sh
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
uv run python scripts/plugin-bootstrap.py check-identity --root .
uv run python scripts/check-plugin-install.py
uv run python scripts/check-remote-host.py
```

The host check installs a temporary Git marketplace with the actual Claude
executable and runs its installed plugins, HTTP MCP,
restoration hooks, Read and Bash. Model responses and backend search data come
from a local deterministic fixture. It writes transcripts, hook observations
and a verification JSON file to an isolated temporary directory and prints that
path. This does not test real-model selection.

For a network whose installation certificates are trusted by the operating
system, enable system certificate roots explicitly for both plugin installations:

```sh
uv run python scripts/check-remote-host.py --system-certs
```

This sets the plugins' `install_system_certs` option for runtime downloads;
ordinary runs keep the default certificate policy. `verification.json` records
the selected option and the Claude version. The verifier accepts host-added
reminder blocks after JSON results and excludes built-in plugins from its
installed-plugin comparison. Other unexpected plugins still fail the check.
Per-case execution completion is provisional: only the final verification pass
confirms the expected outcomes. Successful restoration cases require the skill
body, supporting files, script output, filesystem properties and cleanup;
`local_restore_failed` is accepted only in the designated failure cases.

For actual backend integration, point these variables at an isolated disposable
Qdrant service and a real OpenAI-compatible embedding service:

```sh
MEMFLOW_TEST_QDRANT_URL=http://127.0.0.1:16333 \
MEMFLOW_TEST_EMBEDDING_URL=http://127.0.0.1:18081/v1 \
MEMFLOW_TEST_EMBEDDING_MODEL=BAAI/bge-small-en-v1.5 \
MEMFLOW_TEST_EMBEDDING_DIMENSIONS=384 \
uv run pytest -q tests/test_remote_integration.py tests/test_optional_files_integration.py
```

The remote integration test creates and removes only unique test collections,
uses actual embedding requests, and checks discovery, exact-ID download, restored
files, executable use, cleanup and missing-collection non-provisioning. Both search modes run through the HTTP service. The stdio
regression uses real Qdrant with deterministic embedding vectors and exercises
local add, dense-mode sync to a hybrid collection, local hook selection, and
remote retrieval with orthogonal and tokenless queries. Keep those two
evidence types distinct.

Release validation also requires a native check on each supported non-Linux-x86_64
platform, an authenticated Claude real-model smoke test, and a client on a separate
machine using the deployed URL. The local fixture run cannot establish those
results. For the deployment smoke, ask Claude to select an operator-seeded skill
from its catalog, read a supporting file and run its safe test script; verify that
both MCP and bundle downloads use the configured client-reachable URL.

Debug logging validation uses Linux x86_64 and Claude Code 2.1.220:

- Repository tests cover exact post-dedupe catalogs, inline-body exclusion,
  read observations, private concurrent storage, damaged records, analyzer
  association, optional metadata errors and transport traces in both debug modes.
- Independent worker-process tests stall connection, initialization, retrieval,
  shutdown and the actual DNS executor path. Expired workers are killed and reaped
  before the helper returns, without later context or response logging.
- Backend capacity and real TCP checks cover timed-out operations, queued
  cancellation, slow headers, body chunks and trailers, and recovery after
  capacity is freed.
- Separate helper processes restore concurrent reads to distinct directories
  after waiting more than one second. Deadline checks cover download time,
  lock contention, preservation of prior files and history, and cleanup's
  independent lock budget. These checks do not exercise Claude's parallel
  scheduling.
- The deterministic Claude fixture installs both entries through a temporary Git
  marketplace. It checks saved settings, profile-specific management skills and
  separate private runtimes, then debug on/off, prompt/read identifiers, exact
  model-input catalogs, score delivery, empty output, resume and unavailable
  runtime. Restoration failures, clear, compaction and execution cleanup remain
  included. Local debug cases inject only the backend manager into the installed
  hook/server, using its private interpreter.
- Both profiles are checked with the installation smoke's default 31-second
  cold delay and uv-free warm invocation. Metadata checks verify the shared
  source root, explicit profile selection and absence of duplicated runtime code.
  Ruff, formatting and shared runtime identity checks are also required.

The debug-feature checks use deterministic backend/model fixtures. Live Qdrant,
production embeddings, authenticated model selection, a separate client machine,
Linux arm64 and macOS arm64 were not exercised for this feature. Fixture results
must not be reported as those deployment checks.
