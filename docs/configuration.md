# Configuration

For workload-specific starting profiles, benchmark trade-offs, and a
step-by-step evaluation plan, see [Choosing hyperparameters](tuning.md).

## `NoMem(...)`

```python
NoMem(
    max_tokens=3000,
    core="",
    *,
    user_id="default",
    session_id="default",
    db=":memory:",
    counter=None,
    retrieval_top_k=30,
    packing_strategy="rank",
    archival_ratio=0.3,
    archival_max_ratio=0.9,
    retrieval=None,
    embedder=None,
    reranker=None,
    annotate=True,
    facts_ratio=0.1,
    summary_ratio=0.0,
    compactor=None,
    conflicts=None,
    scope="session",
    resolve_dates=True,
    update_labels=False,
)
```

| Argument | Default | What it does |
| --- | --- | --- |
| `max_tokens` | `3000` | Counter-based cap on the assembled context, except when fixed `core` alone exceeds it. |
| `core` | `""` | Fixed persona or rules, always included first. |
| `user_id` | `"default"` | Scope for facts and conflicts (shared across sessions). |
| `session_id` | `"default"` | Scope for messages and the recent window. |
| `scope` | `"session"` | What archival search reads: `"session"` (this session) or `"user"` (every session of this user, for cross-session recall). `search()`, `search_hits()` and `build_context()` take `scope=` to override it per call. |
| `db` | `":memory:"` | SQLite path, `":memory:"`, a Postgres URL (`postgresql://...`, see [Postgres](postgres.md)), or a shared `SQLiteStore` / `PostgresStore`. |
| `counter` | best available | A `TokenCounter`. `OpenAICounter` if `tiktoken` is installed and loads, else `ScriptCounter`. |
| `retrieval_top_k` | `30` | Matches `build_context` considers per query, packed best first within the archival budget. Set a non-negative integer (0 disables archival retrieval), or `"auto"` for budget-aware depth. (`search()` returns 5 unless you pass `k`.) |
| `packing_strategy` | `"rank"` | Archival selection priority: `"rank"` (existing behaviour), or `"cost"` (experimental relevance per discounted token cost). Does not change search order. |
| `archival_ratio` | `0.3` | Initial share of the available budget reserved for retrieved memories. Set a number from 0 to 1, or `"auto"` for query-aware allocation. Unused share rolls over. |
| `archival_max_ratio` | `0.9` | How far that share may stretch for a direct match that does not fit, taking tokens from the oldest recent turns. Set it to a numeric `archival_ratio` for a fixed slice. With `archival_ratio="auto"` it is a hard upper bound on archival allocation. At 0.9 retrieval can leave 10% for recent conversation; use 0.6 to keep more. |
| `retrieval` | `RetrievalConfig()` | Ranker weights and priors (below). |
| `embedder` | `None` | Optional vector ranker. `None` keeps NoMem model-free. |
| `reranker` | `None` | Optional second pass that reorders the top matches, e.g. `CrossEncoderReranker()` from `nomem.rerank`. See [Retrieval](retrieval.md#optional-reranker). |
| `annotate` | `True` | Rule-based annotation on write (entities, dates, facts). Turning it off also turns off facts and conflicts. |
| `facts_ratio` | `0.1` | Most of the budget the Known-facts card may use. `0` disables it. |
| `summary_ratio` | `0.0` | Budget share for an extractive summary of turns that just left the window. Off by default. |
| `compactor` | `ExtractiveCompactor()` | How dropped turns are summarised. `NullCompactor()` for none. |
| `conflicts` | `ConflictConfig()` | Contradiction detection (below). |
| `resolve_dates` | `True` | Retrieved memories show the date each relative time expression means: "yesterday" said on 8 May 2023 reads "yesterday (7 May 2023)". Rules only; the stored text is unchanged. |
| `update_labels` | `False` | Show retrieved memories oldest to newest and mark the newest of those that share the question's topic on different days `(latest mention of this)`. Helps questions about facts that changed, hurts "how many" questions. See [Facts and conflicts](facts-and-conflicts.md#latest-mention-labels). |

### Budget-aware retrieval depth (opt-in)

```python
from nomem import NoMem

mem = NoMem(max_tokens=4000, retrieval_top_k="auto")  # up to 100 candidates
mem.add_user("I collect antique maps.")
ctx = mem.build_context("What do I collect?")
print(ctx.explain())  # includes the chosen depth
```

| Current `max_tokens` | Automatic Top-K |
| --- | ---: |
| Up to 1,000 | 30 |
| 1,001–2,000 | 50 |
| Over 2,000 | 100 |

The depth is resolved on each context build from the configured total token
budget, not the remaining archival slice. It is a candidate limit, not a
guarantee that all hits fit. The existing budget, archival ratios, ranker
pool, scoping, and packing rules still apply. Explicit integers retain a fixed
depth; `search()` and `search_hits()` are unchanged.

A larger candidate list can improve evidence recall at larger budgets, but
can increase latency and change which recent turns fit. The policy is
opt-in: existing callers retain Top-K 30. Python's
`MemoryService(retrieval_top_k="auto")` also supports this mode, including
per-request context budgets. This is not a proven QA-accuracy improvement.

### Query-aware archival allocation (opt-in)

```python
mem = NoMem(
    max_tokens=4000,
    retrieval_top_k="auto",
    archival_ratio="auto",
    archival_max_ratio=0.9,
)
```

The ordinary numeric default is 30% initially, with stretching up to 90%
for direct matches. The automatic mode starts at the smaller of 30% and
`archival_max_ratio`. It may instead reserve up to the smaller of 90% and
that maximum when:

- more than 2,000 tokens remain after core, facts, and summary reserves;
- the best hit and at least three of the first five ranked hits are direct
  matches outside the recent window that the initial slice would leave;
- each of those counted hits costs at most 64 tokens (stored message cost
  under the configured counter, before retrieval formatting).

This rule uses only the existing retrieval results, not a new search or LLM.
The chosen reservation is logged by `ContextResult.explain()`. The exact
packer, flexible stretching, the recent window, and the total budget still
apply, so reserved tokens are not necessarily used. The maximum is honored
even when set below 30%; 0 disables archival search. Explicit numeric
`archival_ratio` retains the original behavior, including its existing
max-ratio semantics. The configuration is also accepted by Python's
`MemoryService`. Both automatic depth and allocation are independent opt-ins.

This is a conservative heuristic, not a claim of universally higher QA
accuracy. Larger archival reservations can displace recent context.

### Cost-aware archival packing (opt-in)

```python
mem = NoMem(max_tokens=4000, retrieval_top_k="auto", packing_strategy="cost")
```

The cost mode prioritizes each hit by `score / max(10, estimated_line_tokens)**0.25`.
The estimate uses the active counter for its dated and role-labelled archival
line, including guard markup when enabled. Shared headings and
selection-dependent conflict/update labels are excluded from that estimate;
the full rendered block is still counted for every admission. The final
block remains in original retrieval rank (or chronological order with
`update_labels=True`). Both fixed-slice admission and direct-match stretching
use the selected priority. Search depth, archival ratios, scoping, recent
window deduplication, and budget enforcement are unchanged. When both
`archival_ratio="auto"` and `packing_strategy="cost"` are enabled, allocation
is decided from the original ranked hits before cost-based selection. The
individual benchmark results do not establish a combined accuracy gain.
See [Choosing hyperparameters](tuning.md#4-what-the-benchmark-tells-us) for
the measured evidence-recall trade-offs when these policies are combined.

Cost-aware packing can favor concise evidence over lengthy detail; it is
experimental, not a universal quality improvement. A configured reranker
uses rank order instead, since its scores may not share one scale. The
context log explains which strategy is in use. Python's
`MemoryService(packing_strategy="cost")` accepts the same option.

### 4k deep-retrieval preset (opt-in)

```python
from nomem import NoMem

mem = NoMem.deep_retrieval()                 # max_tokens=4000, retrieval_top_k=200,
                                              # retrieval=RetrievalConfig(pool=200),
                                              # archival_ratio="auto"
mem = NoMem.deep_retrieval(max_tokens=8000)  # override max_tokens; the rest stays
mem = NoMem.deep_retrieval(retrieval_top_k=50)  # override any preset field the same way
```

A convenience constructor for the best-measured LoCoMo configuration found
in a 2026-12-21 budget/retrieval-depth sweep (J 78.5, F1 56.3, vs 74.9 J /
54.4 F1 for the 1k default); see
[`research/2026-12-21-locomo-budget-qa-sweep.md`](https://github.com/saswattulo/NoMem/blob/main/research/2026-12-21-locomo-budget-qa-sweep.md)
for the full comparison across configs, including why 8k budgets measured
*worse*. Any keyword argument `NoMem(...)` accepts can be passed to
override a preset field; everything not named stays at the preset's value,
and the plain `NoMem(...)` constructor's own defaults are unchanged. This is
one held-out run, not a new default — validate on your own data before
relying on it in production.

## `RetrievalConfig`

```python
from nomem import RetrievalConfig
```

| Field | Default | What it does |
| --- | --- | --- |
| `pool` | `100` | Candidates taken from each ranker. |
| `fusion` | `"score"` | `"score"` adds keyword and vector scores; `"rrf"` is rank-only Reciprocal Rank Fusion. |
| `rrf_k` | `60` | RRF constant (Cormack et al., 2009); also shapes the rank bonus of rank-only rankers. |
| `keyword_power` | `2.0` | BM25 share of the query's best hit is raised to this power (`"score"` only). |
| `weights` | `keyword 1.0, near 0.95, entity 0.5, time 0.5, vector 1.0, context 0.35, slot 0.5` | Weight of each ranker in the fusion. `near` searches the words of each turn's neighbours; `0` turns it off. |
| `length_penalty` | `0.3` | Hits longer than `length_pivot` characters are scaled by `(pivot / length) ** penalty`. |
| `length_pivot` | `400` | Length (characters) where the penalty starts. |
| `context_same_role` | `True` | Only neighbours said in the same role as the hit get the context lift. |
| `assistant_cue_boost` | `1.6` | For a question about what the assistant said ("the hotel you recommended"), assistant turns' scores are multiplied by this, and a user turn's reply gets the context lift. `1.0` turns it off. |
| `when_time_boost` | `2.0` | For a question that asks for a time ("When did ...", "What year ..."), turns that name a time ("yesterday", "last May", "in 2019") have their scores multiplied by this. `1.0` turns it off. |
| `time_match_boost` | `1.5` | For a question that names a time without asking for one ("What did I do on 4 December?", "... in October 2023?"), turns said in that time or naming it have their scores multiplied by this. `1.0` turns it off. |
| `max_query_terms` | `64` | Longest distinct query words sent to the keyword index. |
| `importance_weight` | `0.3` | Strength of the importance prior. |
| `recency_half_life_days` | `None` | Recency prior; `None` turns it off. |
| `near_dup_bits` | `3` | SimHash distance treated as a near-duplicate. |
| `context_span` | `1` | Neighbouring turns added either side of a top hit. |
| `context_seeds` | `5` | How many top hits get neighbours. |
| `entity_max_df` | `0.02` | Ignore entities that appear in more than this share of messages. |

`RetrievalConfig.legacy()` returns NoMem 0.3's retrieval (RRF, vector 0.15,
context 0.2, no length penalty, no assistant cue) for comparison.

## `ConflictConfig`

```python
from nomem import ConflictConfig
```

| Field | Default | What it does |
| --- | --- | --- |
| `enabled` | `True` | Run the detectors at all. |
| `frame` | `True` | The same-sentence, changed-value detector. |
| `update` | `True` | The update-cue detector. |
| `ended` | `True` | Endings: "I quit / stopped / sold X" links to the earlier present-tense statement about X. |
| `negation` | `True` | "I don't have a car anymore" links to an earlier "I have a car" (needs a news cue such as "anymore"). |
| `candidates` | `20` | Earlier messages checked per update sentence. |
| `min_confidence` | `0.6` | Weakest link that is stored. |
| `vector_min_similarity` | `0.55` | Cosine that counts as "same topic" when an embedder is set. |
| `max_per_message` | `3` | Most links a new message may create. |
| `show_min_confidence` | `0.6` | Weakest link shown as a `[CONFLICT: ...]` marker. |
| `show_per_memory` | `2` | Markers per retrieved memory; `0` hides them. |
| `quote_chars` | `90` | Longest quote of the other memory in a marker. |

## Sharing one database

Several `NoMem` objects can share one store, for example one per session:

```python
from nomem import NoMem, SQLiteStore

store = SQLiteStore("app.db")
alice_work = NoMem(user_id="alice", session_id="work", db=store)
alice_home = NoMem(user_id="alice", session_id="home", db=store)
```

Facts are shared between Alice's two sessions; messages are not, unless a
`NoMem` is made with `scope="user"` (or a call passes `scope="user"`), which
lets its search read both sessions. `PostgresStore` works the same way
([Postgres](postgres.md)). For a
server with many users, [`MemoryService`](server.md#python-memoryservice)
does this for you and adds a lock.
