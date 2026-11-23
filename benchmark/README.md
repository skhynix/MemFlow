# Benchmark

This directory contains benchmark harnesses for evaluating MemFlow.

## Run from a development checkout

With Qdrant and an OpenAI-compatible embedding endpoint configured in the root
`.env` or your shell, run:

```bash
uv run memflow-bench
uv run memflow-bench --suite skillret
uv run memflow-bench --suite skillreason --mode hybrid
uv run memflow-bench --suite skillfeed
uv run memflow-bench --sample 100 --seed 42
```

The default runs SkillRet followed by SkillReason with every query. `--sample N`
selects N queries independently from each selected dataset using a fixed seed
(42 by default). The full document corpus is always retained. N must be positive
and cannot exceed the selected query bank's size.

`--suite skillfeed` evaluates SkillFeed on the shared preparation framework.
Its corpus is reconstructed from the eval file itself (deduplicated by skill
ID) and seeded whole under the same `VECTOR_EMBEDDING_MAX_TOKENS` budget as
the other suites — no per-suite cap. Because every document setting is part
of the collection identity, users with the same embedding endpoint, model,
and budget converge on one reusable collection instead of reseeding. The run
always executes the dense condition and adds dense+rerank when
`MEMFLOW_RERANKER_PIPELINE` is configured (otherwise it says so and runs
dense alone), writing one results JSON per condition to `results/`.

The command downloads missing datasets, prepares a dedicated Qdrant collection
for each dataset, evaluates retrieval, and writes the existing JSON results to
the repository's `results/` directory. SkillReason also writes official-format
predictions JSONL. Existing data is reused without updating its upstream revision.
The first run needs network access for dataset and BM25 resources; SkillRet data
installation also requires Git LFS. Prepared datasets and collections are reused
on subsequent runs.

Each collection stores both dense and BM25 sparse vectors. `--mode dense` and
`--mode hybrid` select the search path while sharing the same collection.
Queries use the public single-query search API, including the configured
reranker. Options override exported environment variables, which override the
root `.env`; omitted settings retain the SDK defaults. SkillReason's default
query instruction applies only to its queries.

Collection names identify the dataset and the inputs used to prepare its vectors.
Changing the corpus, document representation, embedding model, or storage
configuration prepares another collection. Changing search mode, query sampling,
or reranker settings reuses the existing vectors. Interrupted preparation resumes
with missing documents, and incomplete corpora cannot proceed to evaluation.
Old collections are not deleted automatically.

Both datasets retain full document content for storage and sparse retrieval.
Only dense embedding requests apply the shared input budget, defaulting to
32,768 tokens or a positive `VECTOR_EMBEDDING_MAX_TOKENS` override. The budget
and embedding policy are part of the collection identity, so adopting the
prefix policy selects a new collection even when the corpus is unchanged.

To discard the selected prepared collection and embed its corpus again:

```bash
uv run memflow-bench --suite skillret --rebuild

# Explicitly allow deletion in scripts or other non-interactive runs
uv run memflow-bench --suite skillret --rebuild --yes
```

Before deleting an existing collection, `--rebuild` prints the target server,
collection name and current document count, then asks for confirmation with
`[y/N]`. Only `y` or `yes` allows deletion; refusal, EOF and interruption leave
that collection intact and stop the command. Non-TTY input requires `--yes`.
`--yes` requires `--rebuild` and skips only confirmation, retaining warnings and
validation. New collections and ordinary reuse need no confirmation.

Confirmation applies separately to each existing collection. Results from suites
completed before a later cancellation are retained. Collections can be shared by
users with the same corpus and configuration on the same Qdrant server. The local
lock coordinates only processes sharing the same temporary directory and OS user;
confirmation does not detect or prevent other users' concurrent access.

Rebuilding retains downloaded data and affects only the selected benchmark
collections. Use it when a server's model has changed behind the same model name
and endpoint, since configuration-based identification cannot detect that change.

Qdrant and the embedding endpoint must already be running. The command reports
connection failures without starting services. Embedding failures abort the run
instead of substituting fallback vectors. Existing reranker fallback behavior
is preserved. A failed suite stops the command with a nonzero exit status;
results from previously completed suites remain available.

This command is supported in a MemFlow development checkout. `uv run` installs
the default development dependencies, including sparse vector support. The
individual benchmark scripts below remain available with their existing options.

## Available Benchmarks

### `skill_ret_bench` - SkillRet Benchmark

The `skill_ret_bench` subdirectory evaluates **MemFlow retrieval** against the
SkillRet query bank for skill retrieval evaluation.

- **Location**: `benchmark/skill_ret_bench/`
- **Source**: HuggingFace dataset [`ThakiCloud/SKILLRET`](https://huggingface.co/datasets/ThakiCloud/SKILLRET)
- **Data shape**: JSONL skills (test split) as corpus, JSONL queries (test split) with merged `skill_ids` as query bank

For detailed instructions, see [skill_ret_bench/README.md](skill_ret_bench/README.md).

### `skill_reason_bench` - SkillReason-Bench (implicit requests)

The `skill_reason_bench` subdirectory evaluates **MemFlow retrieval** against
SkillReason-Bench, whose 3,729 queries are concise, **implicit** user requests
over a cross-domain corpus of 61,228 skills — each query has exactly one gold
skill. The harness uses the official query instruction and reports single-gold
metrics (Recall@{1,5,10,20}/NDCG@10/MRR@20). Both benchmarks preserve full
corpus content and delegate embedding input limits to the dense embedding layer.
The individual seeding scripts reuse existing vectors by ID: migrating requires
a new collection or `--clear-existing` to regenerate stored content and vectors.
The unified command selects a compatible collection automatically as described
above.

- **Location**: `benchmark/skill_reason_bench/`
- **Source**: HuggingFace dataset `donghongjiang/skillreason-bench`
- **Data shape**: single `skills.jsonl` corpus plus `queries.jsonl` with gold
  `positive_ids` and checksums in `stats.json`

For detailed instructions, see
[skill_reason_bench/README.md](skill_reason_bench/README.md).

### `skill_feed_bench` - SkillFeed (personalized routing, A/B 2 conditions)

The `skill_feed_bench` subdirectory evaluates **MemFlow retrieval alone** on
SkillFeed's counterfactual benchmark: the same task with different user
constraints flips the gold skill, and 58 of the 77 counterfactual samples
share one task description with a different-gold twin — so the subset
measures exactly what query-text-only retrieval (dense and rerank alike)
cannot decide. Its main output is the dense / +rerank comparison; a
follow-up change layers memory-augmented conditions on top.

- **Location**: `benchmark/skill_feed_bench/`
- **Source**: HuggingFace dataset `ggotlogg/SkillFeed` (MIT)
- **Data shape**: one `test.jsonl` (329 samples) whose embedded full skill
  bodies reconstruct the 1,270-skill corpus; no separate corpus file needed

For detailed instructions, see [skill_feed_bench/README.md](skill_feed_bench/README.md).

## Installation

Install the optional plotting dependencies:

```bash
uv sync --extra benchmark

# Install SkillRet data (requires git-lfs).
uv run benchmark/install_benchmark.py skill_ret_bench
# "all" installs SkillRet + SkillFeed (SkillReason keeps its own downloader).
uv run benchmark/install_benchmark.py all --commit-hash-skillret <hash>

# SkillReason uses its separate downloader.
uv run benchmark/skill_reason_bench/download_data.py

# SkillFeed downloads one JSONL over plain HTTPS (no git-lfs).
uv run benchmark/install_benchmark.py skill_feed_bench

# Plot existing SkillReason results without repeating retrieval.
uv run --extra benchmark benchmark/skill_reason_bench/plot_recall_curves.py \
  --results results/skillreason.json --by-domain
```

The `benchmark` extra provides matplotlib. SkillReason downloads through
`huggingface_hub` when separately installed, with a standard-library HTTPS
fallback when it is unavailable.

## Directory Structure

```
benchmark/
├── install_benchmark.py
├── README.md                    # Overall benchmark guide
├── __init__.py                  # Root package
├── skill_ret_bench/            # SkillRet Benchmark
│   ├── README.md
│   ├── __init__.py
│   ├── adapter.py
│   ├── evaluation.py
│   ├── run_skill_ret_bench.py
│   ├── run_seeding.py
│   ├── run_retrieval.py        # Retrieval eval (env path or --mode dense/sparse/hybrid)
│   └── data/                   # Cloned from HuggingFace (gitignored)
├── skill_reason_bench/          # SkillReason-Bench (implicit requests)
│   ├── README.md
│   ├── __init__.py
│   ├── adapter.py
│   ├── evaluation.py
│   ├── download_data.py
│   ├── plot_recall_curves.py
│   ├── run_seeding.py
│   ├── run_retrieval.py
│   └── run_skill_reason.py
├── skill_feed_bench/             # SkillFeed (personalized routing A/B)
│   ├── README.md
│   ├── __init__.py
│   ├── adapter.py
│   ├── evaluation.py
│   ├── run_seeding.py
│   ├── run_retrieval.py
│   └── data/                    # Downloaded test.jsonl (gitignored)
├── preparation.py              # Data and reusable dense+sparse collections
└── runner.py                   # Unified development command
```

Benchmark outputs are stored in the repository-root `results/` directory.

## Adding New Benchmarks

To add a new benchmark, create a subdirectory under `benchmark/` following the structure of `skill_ret_bench/`:

```
benchmark/
└── your_benchmark/
    ├── README.md
    ├── __init__.py
    ├── adapter.py (or equivalent)
    ├── eval.py (or equivalent)
    └── run_benchmark.py
```
