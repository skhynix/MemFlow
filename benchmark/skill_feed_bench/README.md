# SkillFeed Benchmark

This harness evaluates **MemFlow skill routing** against SkillFeed — and its
main product is the **A/B comparison of what retrieval alone can do**:

| # | condition | rerank |
| - | --------- | ------ |
| ① | `dense` | off |
| ② | `dense_rerank` | on |

Both share one dense retrieval base by default (`--retrieval-mode dense`),
so the ②−① delta isolates the reranker. The dataset's personalization axis
(per-sample user constraints) is deliberately **not consumed yet** in this
condition set: the counterfactual subset measures exactly what a
query-text-only system cannot know, and a follow-up change adds the
memory-augmented conditions on top of this harness.

## Why this dataset

- **77 `persona_counterfactual` samples**: the *same task* whose gold skill
  flips when the user constraints change (the pair even shares one task
  description). Measured structure: 58 of the 77 share an identical task
  description with a different-gold twin; the remaining 19 stand alone (no
  twin). For those 58, a system that sees only the query text cannot
  distinguish the twins *in principle* — the counterfactual subset's metrics
  are therefore the ceiling test for query-only retrieval (dense and rerank
  both read the same text).
- **Up to 4 hard negatives per sample** (313 samples have 4, 16 have 3):
  engineered near-misses (`partial_capability`,
  `same_domain_missing_core_action`, …) scored separately via hard-negative
  selection/outrank rates.
- Corpus scale (1,270 unique skills after dedup) is smaller than SkillRet's
  6,006 — do **not** place these numbers next to SkillRet numbers (e.g.
  R@10 0.806). Report only "on the SkillFeed bench: ① vs ②" style deltas.

## Dataset

- **HuggingFace**: https://huggingface.co/datasets/ggotlogg/SkillFeed (MIT)
- **Description**: "Personalized Skill Routing for LLM Agents with a
  Counterfactual Benchmark" (github.com/DreamZouz/SkillFeed — reference only;
  that repo carries no license, so no code was copied; only the MIT-licensed
  HF data is used)

One file does everything: **`test.jsonl`** (329 samples, ~27 MB). Every
sample embeds the *full* body (`skill_body_is_full: true`) of its ground
truth and hard negatives, so the benchmark corpus is reconstructed from the
eval file alone; the 2.9 GB `skills_indexed_full.jsonl` is never downloaded.

Sample schema (fields the harness uses):

```
sample_id, split_group_id, label_type          # matched | persona_counterfactual
task: {name, description, core_requirements[]}  # description = the query
user_context_constraints: {country_region, language, preferred_platforms[],
                           payment_methods[], other_constraints[]}   # personalization signal
ground_truth_skill:   {skill_id, skill_name, skill_category, skill_description,
                       skill_body_excerpt, skill_body_is_full, folder, evidence}
hard_negative_skills[3..4]: {…same fields…, type, reason}
```

Measured stats: 252 `matched` + 77 `persona_counterfactual`; 328 unique gold
skills, 1,057 unique hard negatives, 115 in both → **1,270 unique corpus
skills** for the default `gt+hardneg` mode (`--corpus-mode gt` keeps 328 for
smoke tests only).

### Conversions (deterministic — no LLM, no randomness)

- **Corpus**: each skill becomes a `SkillRecord` with ID
  `skillfeed:<dataset skill_id>` (the ID, not the name, is the join key —
  they differ for ~2% of skills), title=`skill_name`, content=full body,
  `user_id=benchmark` (the preparation framework's fixed benchmark user) for
  the whole corpus.
- **Query**: `task.description`, whitespace-normalized (optionally
  `--include-core-requirements` appends the acceptance criteria).
- **Gold**: exactly one ID per sample → binary qrels by construction.
- **Constraints**: carried on each loaded query unchanged
  (`SkillFeedQuery.constraints`) so downstream stages can consume them; no
  retrieval stage reads them yet.

## Installation

```bash
uv run benchmark/install_benchmark.py skill_feed_bench
# -> benchmark/skill_feed_bench/data/SkillFeed/test.jsonl (plain HTTPS, no git-lfs)
```

Rerank conditions need `MEMFLOW_RERANKER_PIPELINE` plus the provider extra
(`--extra openai` / `--extra ollama`) per [.env.example](../../.env.example).

## Usage

### 1. Seed the corpus

```bash
uv run benchmark/skill_feed_bench/run_seeding.py --corpus-mode gt+hardneg
```

The seeder is a thin client of `benchmark/preparation.py`: it computes the
same fingerprint-named collection identity (`memflow_bench_skillfeed_<fp>`)
as `memflow-bench --suite skillfeed` and seeds, repairs, and completes that
one collection — a rerun only embeds records the collection is missing, and
documents are stored whole under the shared
`VECTOR_EMBEDDING_MAX_TOKENS` budget (default 32,768 tokens) like every
other suite. Each corpus mode has its own fingerprint-named collection
(`--corpus-mode gt` is a separate, smaller corpus). `--rebuild`
(`--yes` to skip the prompt) deletes and re-embeds the collection.

Because the corpus is embedded whole, records above ~28.4K characters reach
the shared embedding server's content-specific stall range — if a seed
request hangs, that is the known cause (see the project notes on the
embedding-server hang), not a configuration error.

### 2. Run the A/B matrix

```bash
# both conditions (env or .env supplies Qdrant/embedding + reranker config)
uv run benchmark/skill_feed_bench/run_retrieval.py \
  --conditions all --k-values 1 5 10
```

Evaluation runs against the same shared fingerprint-named collection the
seeder manages (it is read-only: an absent or incomplete collection aborts
instead of paying for embeddings). One results JSON per condition
(`…_dense.json`, `…_dense_rerank.json`); when both conditions run in the
same invocation, the reranked JSON embeds a **rank-flip report** (① vs ②)
and every JSON records the collection name and corpus fingerprint. Guards
that fail loudly instead of measuring a silently degraded pipeline:

- rerank conditions without `MEMFLOW_RERANKER_PIPELINE` → refused;
- a reranker pipeline that fails to build (dead endpoint, bad model name)
  would silently degrade to retrieval order — the runner forces pipeline
  construction up front and aborts instead of measuring ② ≡ ①.

Counterfactual subset only (the ceiling test for query-only retrieval):

```bash
uv run benchmark/skill_feed_bench/run_retrieval.py --conditions all \
  --label-filter persona_counterfactual
```

### The unified command

`uv run memflow-bench --suite skillfeed` prepares the identical collection
(same fingerprint identity, seeded BM25 sparse vectors, `--mode hybrid`
supported) and runs the same A/B conditions end to end: it always executes
the dense condition and adds dense+rerank only when
`MEMFLOW_RERANKER_PIPELINE` is configured (it announces the skip instead of
duplicating the dense run), writing per-condition results JSONs that match
the matrix above. Both entry points share the same services and corpus —
endpoints and settings resolve from the root `.env` and the process
environment (the standalone scripts let `.env` win over exported variables,
as the other suites' scripts do, while the unified command follows the SDK
contract and lets exports win), and all corpus records live under the
`benchmark` user in the fingerprint-named collection. The standalone
commands above remain the way to get label filters, custom k values, and
seeding/evaluation as separate steps.

## Metrics

Standard binary IR metrics (same definitions as skill_ret_bench): MRR, MAP,
Hit@k, P@k, R@k, F1@k, NDCG@k — plus SkillFeed-specific views:

- **`label_stratified_metrics`** — overall metrics split by `matched` /
  `persona_counterfactual`. The counterfactual subset is where personalization
  would be required; read it as the headroom measurement.
- **`hard_negative_metrics`** — `hard_negative_selected_at_k` (a near-miss
  made top-k) and `hard_negative_outranks_gold_at_k` (best near-miss above
  best gold, or gold outside top-k while a near-miss is inside). Because the
  overall outrank rate also moves when a near-miss leaves top-k while gold
  stays outside the window, the JSON additionally reports
  `hard_negative_outranks_gold_in_coverage_at_k` — the same rate restricted
  to samples whose gold could enter the window; compare that across
  conditions for real discrimination.
- **`flip_report`** — per-sample gold rank change (improved/regressed/
  unchanged tallies by label, mean Δrank, and the ranked flip lists — the
  case studies to cite in the MR). A baseline rank of None (gold outside the
  retrieval window) sorts first in the improved list; an augmented None
  leads the regressed list.

## Reproducibility notes

- All conversions and seeding are deterministic; every results JSON records
  args plus an env snapshot of retrieval/rerank knobs (no API keys).
- Retrieval is sequential single-string `MemFlow.search` — batch/list queries
  bypass the reranker, one of the two conditions under evaluation.
- Changing embedding model/dimensions requires a fresh collection and a full
  re-seed (library rule; nothing here re-embeds silently).
