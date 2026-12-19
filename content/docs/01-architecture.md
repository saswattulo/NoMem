# Architecture

NoMem keeps everything for one deployment in **one SQLite file** (or an
optional Postgres database, or in-memory for tests). There is no separate
vector database, no background worker and no server requirement — `nomem
serve` and `nomem mcp` are optional wrappers around the same library.

## The three tiers

| Tier | What it holds | Storage | Scope |
| --- | --- | --- | --- |
| **Core** | A fixed persona/rules string, plus a *Known facts* card | `slots` and `facts` tables | user |
| **Working** | The recent conversation, as a contiguous window | `messages` | user + session |
| **Archival** | Every message ever stored, retrieved on demand | `messages`, an FTS5 index, annotations, optional vectors | user + session, or every session of the user with `scope="user"` |

Facts are scoped to the user (not the session), so a fact learned in one
session is available in the next one.

## Data flow: a message going in

`NoMem.add(role, content)` in `nomem/core.py` runs the following under one
transaction and one lock (`_store_lock` / `_locked`, `nomem/core.py`), with
no model call except an optional embedding:

1. **Validate and store verbatim.** `_check_timestamp` rejects a timestamp
   that dates can't be computed from (for example, a value that looks like
   milliseconds) before anything is written. The message's exact text,
   token count and timestamp are stored by `SQLiteStore.add_message`
   (`nomem/store.py`); `timestamp=` lets you import an old transcript with
   its real date.
2. **Normalize and index for keyword search.** `nomem/textnorm.py` turns
   the text into the form keyword search indexes (`index_text`): NFKC
   normalization, zero-width/bidi-control stripping, case folding,
   look-alike (Cyrillic/Greek-to-Latin) mapping inside mixed-script words,
   and character-pair segmentation for unspaced scripts (Chinese, Japanese,
   Thai, Lao, Khmer, Myanmar). This is what SQLite's FTS5 table actually
   indexes; the stored message text is untouched. `flags()` records
   `hidden-chars` / `mixed-script` warnings in the message's metadata.
3. **Annotate it with rules.** `nomem/annotate.py`'s `annotate()` produces
   an `Annotation`: named-entity-like candidates (`entities`), keyphrases,
   resolved time ranges (`parse_times`, backed by `nomem/temporal.py`), an
   importance score, an exact-duplicate hash (`norm_hash`) and a
   near-duplicate hash (`simhash`, 64-bit SimHash over word 2-shingles).
4. **Extract slot facts.** `extract_slots` (`nomem/annotate.py`) reads
   first-person statements for a fixed set of attributes (name, age,
   location, job, employer, diet, relationship, "my `<thing>`", allergy,
   intolerance, medication, accessibility, likes/dislikes) and is
   deliberately conservative — questions are skipped, and only an asserted,
   first-person, non-hypothetical clause writes a fact. Before extraction,
   each clause is read for scope cues (`nomem/scope.py`: negation,
   hypothetical, hedge, "about someone else", one-off/episodic) in the
   ConText/NegEx style from clinical NLP, so "if I get the job, I'll move to
   Berlin" and "my sister isn't vegetarian" write nothing. A new value for a
   single-valued slot *closes* the old row (`valid_to`, `closed_by`) instead
   of deleting it — slots are bi-temporal, so `fact_history()` can show what
   used to be true.
5. **Check for contradictions.** `nomem/conflicts.py`'s `detect()` compares
   the new message's clauses against earlier ones with three/four rule
   families (slot, frame, update-cue, negation — see
   [03-conflict-resolution.md](03-conflict-resolution.md)) and links any
   match it finds via `SQLiteStore.add_conflict`. Nothing is deleted or
   overwritten; both memories are kept and the link carries a confidence
   score.
6. **Index neighbours.** Short exchanges (both turns at most 400
   characters) have each other's words indexed into a separate low-weight
   FTS table (`near_fts`, via `SQLiteStore.near_contents`/`near_scored`), so
   a short reply like "Three times a week" that shares no words with the
   question it answers can still be found from the question's words.
7. **Optionally embed it.** If an `Embedder` was configured (see
   [02-retrieval-and-reranking.md](02-retrieval-and-reranking.md)), the
   message's vector (and half of its short neighbours' vectors, via
   `Embedder.neighbour_weight`) is computed and stored with
   `SQLiteStore.add_vector`. If the embedder raises, `add()` logs a warning
   and stores the message without a vector rather than failing the write.

## Data flow: a context coming out

`NoMem.build_context(query=...)` (`nomem/core.py`) assembles one prompt
under a hard `max_tokens` budget, in priority order, logging every decision
as a `LogEntry` (`nomem/models.py`) as it goes:

1. **Core.** The configured persona/rules string, always included first.
2. **Known facts.** Current slot facts and pinned facts (`remember()`),
   query-relevant ones first, using at most `facts_ratio` of the budget
   (default up to 10%). Matching is by meaning, not shared keywords — "what
   do I do for a living?" matches the `job` slot.
3. **Retrieved memories.** The best matches for `query`, produced by
   `nomem.retrieval.Retriever.search` (see
   [02-retrieval-and-reranking.md](02-retrieval-and-reranking.md)), each
   rendered with its date, any relative dates resolved
   (`Message.dated_content`, backed by `nomem/temporal.py`'s `dated()`) and
   any `[CONFLICT: ...]` marker. They get roughly 30% of the remaining
   budget by default, and the slice can stretch up to 90% for direct
   matches that don't otherwise fit, taking the extra tokens from the
   oldest turns of the recent window.
4. **Recent conversation.** The contiguous recent window, newest-first,
   until the budget is used up.
5. **Optional extractive summary.** Off by default. When enabled,
   `nomem/compactor.py`'s `ExtractiveCompactor` folds turns that just fell
   out of the recent window into a short summary made of quoted sentences
   — never a paraphrase. `NullCompactor` (the alternative) just drops
   overflow, a pure sliding window. There is intentionally no
   LLM-based compactor (see [03-conflict-resolution.md](03-conflict-resolution.md)
   and [05-timeline.md](05-timeline.md) for why).

Unused budget rolls forward to the next part. `ContextResult`
(`nomem/models.py`) exposes `.text` (the assembled string, guaranteed
`<= max_tokens`), `.usage()` (tokens spent per part), `.gauge()` (a one-line
bar), `.budget_map()` (a cell-per-fraction-of-budget breakdown by part) and
`.explain()` (a full human-readable dump of what was included, dropped and
why — see "Transparency" below).

There are two ways to read memory: `search()` / `search_hits()` return
ranked hits directly ("packed search" in the benchmarks packs those hits
best-first into a token budget); `build_context()` is the full agent-ready
context including facts and the recent window. `build_context()` scores
marginally lower on benchmark answer-accuracy than packed search because it
reserves budget for recent turns that a live agent needs but a benchmark
question rarely does.

## Module map

| Module | Role |
| --- | --- |
| `nomem/core.py` | The `NoMem` class: the public API, the write path (`add`), the read path (`build_context`), locking, forgetting/erasure |
| `nomem/store.py` | `SQLiteStore`: all persistence — messages, FTS5 index, slots, conflicts, vectors, neighbours, WAL/locking, scrub/erase |
| `nomem/pg_store.py` | The optional Postgres-backed store (BM25-equivalent search in SQL, pgvector for vectors), same interface as `SQLiteStore` |
| `nomem/retrieval.py` | `Retriever`: fuses the per-ranker candidate lists into one ranked result (hybrid, LLM-free) |
| `nomem/rerank.py` | `CrossEncoderReranker`: optional second-pass reordering of the top candidates with a small (22M-parameter) cross-encoder |
| `nomem/annotate.py` | Per-message annotation on write: entities, keyphrases, importance, hashes, slot extraction |
| `nomem/conflicts.py` | Contradiction detection: slot/frame/update-cue/negation detectors, confidence scoring |
| `nomem/scope.py` | ConText-style negation/hedge/hypothetical/experiencer scope detection used by both slot extraction and conflict detection |
| `nomem/temporal.py` | Rule-based relative-date resolution ("yesterday", "last Friday", tense-aware weekdays, ranges, seasons, ...) |
| `nomem/textnorm.py` | Unicode-correct normalization and tokenization used for indexing and duplicate detection |
| `nomem/updates.py` | Optional "latest mention" labeling of retrieved memories that cover the same topic on different days |
| `nomem/guard.py` | Rule-based detection of instruction-like text in stored memories (prompt-injection guard) |
| `nomem/ann.py` | `VectorIndex`: exact vector search below a size threshold, a pure-NumPy IVF index above it |
| `nomem/embed.py` | `Embedder` implementations: `Model2VecEmbedder`, `SentenceTransformerEmbedder`, `HashingEmbedder` |
| `nomem/compactor.py` | `ExtractiveCompactor` / `NullCompactor`: what happens to turns that fall out of the recent window |
| `nomem/models.py` | Core data structures: `Message`, `LogEntry`, `ContextResult` |
| `nomem/validate.py` | Input validation shared across the library, server and MCP tools |
| `nomem/scope.py`, `nomem/tokens.py` | Scope cues; token counting (`tiktoken` if installed, a deterministic approximate counter otherwise, with an offline fallback) |
| `nomem/service.py` | `MemoryService`: a thread-safe wrapper over one SQLite file serving many users/sessions, used by the HTTP API, MCP server and inspector |
| `nomem/http_api.py` | `nomem serve`: a standard-library-only JSON HTTP API (`/v1/messages`, `/v1/context`, `/v1/search`, `/v1/facts`, `/v1/conflicts`, `/v1/stats`, `DELETE /v1/users/{id}`) |
| `nomem/mcp_server.py` | `nomem mcp`: an MCP server exposing `remember`, `recall`, `search_memory`, `list_facts`, `pin_fact`, `list_conflicts`, and opt-in `erase_all_memories` |
| `nomem/inspector.py` | `nomem inspect`: a read-only, single-page browser UI over one store (messages, facts, conflicts, ad-hoc search) |
| `nomem/auth.py` | Per-tenant API key handling (hashing, lookup) for the server |
| `nomem/integrations/` | Framework adapters (Claude API, OpenAI Agents SDK, LangChain, LangGraph, LlamaIndex, CrewAI), all sharing one `MemoryToolkit` |
| `nomem/cli.py` | The `nomem` command-line entry point (`serve`, `mcp`, `inspect`, `logo`) |

## Transparency

Every decision `build_context()` makes is recorded: what was included, what
was dropped (and why), what was retrieved (and by which rankers), what was
skipped as a near-duplicate, what was stretched beyond its default slice,
and what was summarized. `result.explain()` renders this as a token gauge
plus a budget map (one cell per roughly 1/30th of the budget, broken down by
core/facts/retrieved/summary/recent) followed by the list of decisions. This
is something extraction-at-write-time memory systems structurally can't
offer: there is no way to ask an LLM-based extractor afterward why it chose
to drop a particular detail, because the decision was made once, at write
time, and the original wording is gone.

## Worked example: one conversation end to end

```python
from nomem import NoMem

mem = NoMem(max_tokens=300, user_id="saswat", db="memory.db")
mem.add_user("I live in Pune and work as a backend engineer.")
mem.add_user("My flight to Tokyo leaves at 9am on Friday.")
mem.add_user("I moved to Bangalore last week!")
mem.add_user("Actually my flight got moved to 11am.")

ctx = mem.build_context(query="when is my flight, and where do I live now?")
print(ctx.text)
print(ctx.explain())
```

Walking through what each `add_user()` call does (see "Data flow: a message
going in" above):

1. `"I live in Pune..."` is stored verbatim, indexed for keyword search, and
   `extract_slots` reads two first-person assertions: `location = Pune` and
   `job = backend engineer`. No conflict yet — these are new slots.
2. `"My flight to Tokyo leaves at 9am on Friday."` is stored and indexed;
   `nomem.temporal` resolves "Friday" against this message's own timestamp
   (tense-aware: "leaves... on Friday" reads as a future plan, so it
   resolves forward to the next Friday, not back). No slot pattern matches
   "flight", so this becomes a plain archival memory, found later by
   keyword/vector/time ranking rather than the Known-facts card.
3. `"I moved to Bangalore last week!"` triggers the `slot` detector: a new
   value for the single-valued `location` slot. The old row
   (`location = Pune`) is closed (`valid_to` set, `closed_by` pointing at
   this message) rather than deleted, and a conflict link is recorded
   between the two messages.
4. `"Actually my flight got moved to 11am."` matches the `update` detector:
   the cue "actually... moved" plus the shared topic "flight" plus a
   changed time value (09:00 -> 11:00), against the earlier flight message,
   from the same speaker. A conflict link is recorded; both messages stay.

`build_context()` then assembles, in order: the Known-facts card (`location:
Bangalore (since ...; before that Pune, said ...)`, `job: backend
engineer`), the retrieved memories relevant to "flight" and "live" (the
flight-time message, shown with its `[CONFLICT: ...]` marker pointing at
the 11am update, and the Bangalore-move message), and whatever of the
four-turn recent window still fits the 300-token budget. `ctx.explain()`
shows exactly which of these four messages were included, which (if any)
were dropped for budget, and which ranker(s) found each retrieved memory —
all of it reconstructed from rules and the stored annotations, with zero
model calls.

## Code size

Roughly 9,000 lines of Python across `nomem/` as of this writing (`core`,
`store`, `pg_store`, `retrieval`, `annotate`, `temporal`, `conflicts`,
`scope`, `textnorm`, `ann`, `compactor`, `embed`, `service`, `http_api`,
`mcp_server`, `inspector`, `cli`, `integrations`). Python 3.10-3.13. CI
includes a code-complexity gate (radon/xenon; no function worse than rank
C) — see `CONTRIBUTING.md`.
