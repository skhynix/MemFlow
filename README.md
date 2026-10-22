# MemFlow

## Python API

MemFlow stores and retrieves skills through its Python API. Install the
locked development environment with `uv sync --locked --dev`. There are no
public `memflow` or `memflow-mcp` console commands.

The Python API provides add, search, get, sync, and delete operations:

```python
from memflow import MemFlow, SkillRecord

memory = MemFlow()  # Qdrant, configured from the environment and CWD .env
record = SkillRecord(title="Release checks", content="Check tests and release notes.")
memory.add(record)
hits = memory.search("prepare a release", user_id="default")
stored = memory.get_skill(record.id)
memory.delete(record.id)
```

`add` accepts a record or a list; `add_async` also accepts keyword-only
`max_workers`. Records must have `kind="skill"`. `search` and `search_async`
likewise accept only `kind="skill"`. File indexing uses `add_skill(path)` and
`sync_skill(path_or_id)`. `get_skill` accepts an ID, title, or frontmatter name;
MCP `read_skill` accepts an exact ID only.

The constructor is keyword-only: `MemFlow(store=store, use_env=False)` supports
an injected store without service initialization. Without an explicit store,
`use_env=True` loads CWD `.env` with shell settings taking precedence and uses
Qdrant. `MEMFLOW_BACKEND`, if supplied, must be `qdrant`. The default collection
name is `memflow_skills`. Set `QDRANT_COLLECTION_NAME` or pass
`collection_name` to `QdrantStore` to select another collection; an explicit
constructor argument takes precedence over the environment.

## Optional MemMachine memory queries

MemMachine is a separate source for existing episodic and semantic memory.
Install its optional SDK with `uv sync --extra memmachine` and call the query
module explicitly:

```python
from memflow.memmachine_memory import MemMachineMemoryClient

client = MemMachineMemoryClient(
    base_url="http://localhost:8080", org_id="default", project_id="memflow"
)
try:
    response = client.search(
        "What are my release preferences?",
        user_id="alice",
        set_metadata={"user_id": "alice"},
    )
finally:
    client.close()
```

The project must already exist. Episodic memory uses the supplied `user_id`
metadata filter; `set_metadata` must match the server's existing semantic set
configuration for that user. The example mapping is valid only for a server
configured that way. The SDK response retains both memory types without
conversion to skill records. This module does not create projects, write or
delete memory, or participate in skill search, hooks, MCP, or benchmarks.

`MemMachineMemoryClient.from_env()` reads the optional `MEMMACHINE_*` process
settings in [.env.example](.env.example). It does not load an env file. Import,
construction, and `from_env()` do not load the SDK or connect; the first valid
search does. Close the client when finished; a closed client cannot search.

## Benchmarks

The [benchmark harnesses](benchmark/README.md) evaluate skill retrieval with
SkillRet and SkillReason-Bench. Install optional plotting dependencies with
`uv sync --extra benchmark`.

The SkillRet benchmark is installed directly from HuggingFace (requires
git-lfs):

```bash
git lfs install
uv run benchmark/install_benchmark.py skill_ret_bench
uv run benchmark/install_benchmark.py skill_ret_bench --commit-hash-skillret <hash>
```

SkillReason-Bench has a separate downloader and supports official metrics,
predictions, and Recall@k plots from saved results:

```bash
uv run benchmark/skill_reason_bench/download_data.py
uv run --extra benchmark benchmark/skill_reason_bench/plot_recall_curves.py \
  --results results/skillreason.json --by-domain
```

See the [SkillReason-Bench guide](benchmark/skill_reason_bench/README.md) for
seeding, retrieval, evaluation, and plotting options.
