# Retrieval, reranking and re-indexing

All of this is LLM-free: classical information retrieval plus, optionally,
a small static embedding model and a small cross-encoder, neither of which
is generative.

## The rankers

`nomem.retrieval.Retriever` (`nomem/retrieval.py`) runs several rankers over
one user's archival messages, each returning up to `pool` (100) candidates,
then fuses them:

| Ranker | Finds | Default weight |
| --- | --- | --- |
| `keyword` | BM25 matches from the FTS5 index | 1.0 |
| `vector` | Nearest neighbours by embedding (optional) | 1.0 |
| `near` | Turns whose *neighbours* match the query (catches short replies) | 0.95 |
| `entity` | Messages sharing a named entity with the query (entities appearing in over 2% of turns are ignored, to stop common names matching everything) | 0.5 |
| `time` | Messages about a date the query mentions | 0.5 |
| `slot` | Messages that set a fact the query asks about ("what do I do for work?" finds the `job` slot) | 0.5 |
| `context` | Turns either side of a strong hit, same speaking role | 0.35 |

### Fusion: scores, not just ranks

The default fusion (`RetrievalConfig.fusion="score"`) sums what each ranker
contributes:

- **keyword:** `weight * (bm25 / best_bm25) ** 2` — BM25 has no fixed
  scale, so it's taken relative to the query's best keyword hit and squared,
  so a hit far behind the best one counts for little.
- **near:** BM25 over each turn's neighbours' words, relative to the best
  *direct* keyword hit, squared, at weight 0.95 — kept just under 1 so a
  turn that says the query's words itself still ranks above one that merely
  sits next to a turn that does.
- **vector:** `weight * cosine` — cosine already has a fixed scale, so a
  weak semantic match stays weak even if it happens to be the best one
  available.
- **entity / time / slot / context:** these only produce a rank, so they
  add a reciprocal-rank-fusion term, `weight * (rrf_k + 1) / (rrf_k + rank +
  1)`, worth `weight` at rank 1.

An earlier version (`RetrievalConfig.legacy`, NoMem 0.2/0.3's default) used
rank-only Reciprocal Rank Fusion for everything, which treated the keyword
rank-1 and rank-20 hits as nearly equal and let long turns that merely
repeated a query word outvote a short turn that was semantically correct.
Switching keyword and vector to score fusion took LongMemEval turn
recall@5 from 57.1% to 78.7% (see [05-timeline.md](05-timeline.md)) — the
single biggest retrieval-accuracy change in the project's history, bigger
than any embedding-model swap.

### Reordering after fusion

After fusion, several adjustments reorder the candidate list:

- **Importance prior:** `1 - w/2 + w * importance` (`importance_weight`,
  default 0.3), where importance comes from rule-based signals (numbers,
  names, dates, first-person statements).
- **Optional recency prior** (`recency_half_life_days`, off by default):
  favours newer memories.
- **Long-turn penalty:** `(400 / length) ** 0.3` for turns over 400
  characters — a pasted document or a long answer would otherwise win on
  word-overlap volume alone.
- **Assistant cue:** when the question asks about something the assistant
  said ("the restaurant you recommended"), assistant turns are boosted
  `assistant_cue_boost` (1.6x by default); a user turn's matching reply gets
  the lift too even though its role differs.
- **"When" cue:** when the question asks for a time ("When did...", "How
  long ago..."), turns naming a resolved time get `when_time_boost` (2x) —
  the answer to a "when" question is usually the turn that states a time,
  not the one that best repeats the question's words.
- **Named-time cue:** when the question names a time without asking for one
  ("What did Sam do on 4 December 2023?"), turns in or about that time get
  `time_match_boost` (1.5x).
- **Near-duplicate collapse:** SimHash within 3 bits is treated as one hit.
- **Context expansion:** the turns either side of the top 5 hits are added,
  same role only, so an answer spanning two turns arrives whole.

`search_hits()` reports which rankers found each result and at what rank,
e.g. `matched by keyword#1, entity#1, slot#1` — this is part of the
transparency story in [01-architecture.md](01-architecture.md): a caller
can see *why* a memory was retrieved, not just that it was.

## Optional vectors

`Model2VecEmbedder` (`pip install "nomem-ai[embed]"`, model
`minishlab/potion-base-8M`) is the recommended default: an 8M-parameter
static (non-generative) embedding model, CPU-only, about 30 MB, fast enough
to embed every message on write. It lifts LoCoMo search recall@5 from 59.6%
to 62.3%, and LongMemEval turn recall@5 from 72.0% to 78.7% (100-question
spread). A stronger alternative, `SentenceTransformerEmbedder` with
`BAAI/bge-small-en-v1.5`, reaches 63.9% LoCoMo recall@5 at higher cost.
`HashingEmbedder` (character n-gram hashing, no model at all) is available
for fully offline use and tests, scoring below keyword-only search. If no
embedder is configured, the core system still works on rules alone (see
"Rules-only" below). Each stored vector is the turn's own embedding plus
half the embedding of its short neighbours' text, for the same reason the
`near` ranker exists: it helps short replies surface for the question they
answer.

## Optional cross-encoder reranker

`CrossEncoderReranker` (`nomem/rerank.py`, `pip install "nomem-ai[rerank]"`,
default model `cross-encoder/ms-marco-MiniLM-L6-v2` — a 22M-parameter
classifier, not a generative model, run via ONNX Runtime int8, ~23 MB)
reorders the top `depth` (default 50) hits from the first pass by reading
the query and each candidate message together, rather than scoring the
message on its own words. This is what finds replies like "Three times a
week" for "How often does Mel run?" when the first pass's score alone
wasn't high enough. The reranked order is blended with the first pass's
order via reciprocal rank fusion, so one bad cross-encoder score can't drop
a strong first-pass match entirely.

Measured impact (LoCoMo, Model2Vec, 1,000-token budget, 4 CPU cores):

| | R@5 | context recall | multi-hop | temporal | open-domain | single-hop | query p50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| without | 63.8 | 77.1 | 52.8 | 83.1 | 42.8 | 86.5 | 7 ms |
| with (`depth=50`) | **68.2** | **80.5** | **56.1** | **86.5** | **46.2** | **90.0** | 196 ms |

LongMemEval (all 470 questions, Model2Vec, 1,000 tokens): context recall
83.6 -> 85.9, turn R@5 79.3 -> 81.6, session R@5 93.3 -> 95.8, at roughly
800 ms per query (LongMemEval's turns are longer). It's off by default
because NoMem's own search is a few milliseconds and needs no model;
`nomem serve --rerank` / `nomem mcp --rerank` turn it on server-side.
Introduced in PR #35, released in 0.6.0.

## Rules-only (no embedder, no reranker)

With no embedder configured at all — keyword, entity, time, slot and
context rankers only — LoCoMo search recall@5 is 61.5% vs. 63.8% with the
default embedder, a gap of only a few points. This matters for the "no LLM,
and no dependencies at all" use case: the core package has zero
dependencies, and everything above keyword search is an optional,
independently installable extra.

## Re-indexing as data grows

NoMem's indexes update incrementally on every write — there is no periodic
re-indexing job. What changes as a store grows is which search path is
used:

- **Keyword search (SQLite FTS5):** profiling a 100,000-message store
  (`docs/scaling.md`) found that the slow part was never FTS5 itself but how
  it was filtered. User-scoped keyword search used to filter the FTS table
  by `user_id`, forcing SQLite to read every matching row; it now takes the
  store-wide BM25 top 4,000 and keeps this user's rows by primary-key
  lookup (falling back to the filtered query only if that doesn't fill
  `k`). Session-scoped search (also run on every write that contains an
  update cue, to find the statement being updated) used to scan the whole
  store; in stores created by 0.4.0+ the FTS row id equals the message id,
  so a session's search seeks directly to that session's id range.
- **Vectors:** `nomem.ann.VectorIndex` does an **exact** cosine scan below
  200,000 vectors per scope (a 100k-vector exact scan takes 2-3 ms — vector
  search was never the scaling bottleneck) and switches to a pure-NumPy
  **IVF (inverted file) index** above that threshold, with no new
  dependency. IVF recall@10 vs. exact is 0.97-0.99, at roughly 2x the speed
  at 200k vectors and 2.5x at 1M. `IndexConfig` controls the switchover
  point and the IVF parameters.
- **Entity/session lookups and conflict checks:** indexed and limited to
  one query per candidate (previously roughly 185 SQL queries per
  `build_context()` call at scale), and vectors are held as one contiguous
  float32 matrix instead of per-vector Python lists (4 bytes per number
  instead of roughly 30).

Net effect at 100,000 messages for one user (`benchmarks/scale_bench.py`,
4 CPUs): `search(k=10)` p50/p95 went from 93/202 ms to **34/59 ms**,
`build_context` from 215/342 ms to **55/78 ms**, and peak RSS of a reading
process from 1,310 MB to **252 MB**, with retrieval results unchanged
(same recall to the decimal on the full LoCoMo/LongMemEval retrieval
benchmarks). See [04-benchmarks.md](04-benchmarks.md) for the full scale
table and `docs/scaling.md` for the complete methodology.

### Postgres as an alternative store

`nomem/pg_store.py` implements the same store interface as `SQLiteStore` on
top of Postgres, with BM25-equivalent full-text search in SQL and pgvector
for vectors, for deployments that already run Postgres or need multiple
writers against one database rather than one file. SQLite remains the
default and the only backend used in the published benchmarks.
