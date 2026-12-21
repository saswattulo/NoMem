# How it works

NoMem's design fits in one line: **store verbatim, index richly, decide at
read time.** Nothing is rewritten when it is stored, and nothing is decided
until a question is asked.

## Why no LLM

LLM-based memory layers pay a model call per write, store a paraphrase, and
decide what matters before the question is known. NoMem uses rules, hashes
and ranking instead, and leaves the reasoning to your agent's own model at
answer time. An optional small embedding model can add a vector ranker. The
full rationale is in [Design and research](research.md).

## The three tiers

| Tier | What it holds | Storage | Scope |
| --- | --- | --- | --- |
| **Core** | Fixed persona or rules, plus a *Known facts* card | `slots` and `facts` tables | `user_id` |
| **Working** | Recent conversation, as a contiguous window | `messages` | `user_id` + `session_id` |
| **Archival** | Every message ever stored, retrieved on demand | `messages`, FTS5, annotations, optional vectors | `user_id` + `session_id`, or every session of the user with `scope="user"` |

Everything lives in one SQLite file (or `:memory:`). Facts are scoped to the
user, so a fact learned in one session shows up in the next; messages are
scoped to the session. With `scope="user"`, archival search reads every
session of the user, so a new chat can recall what was said in earlier ones
(see [Cross-session recall](#cross-session-recall)).

## Write path

`mem.add(role, content)` does, in one transaction:

1. **Store the message verbatim**, with its token count and timestamp. Pass
   `timestamp=` (epoch seconds) to import an old transcript.
2. **Index it** in SQLite FTS5 (BM25 keyword search).
3. **Annotate it with rules**: named entities, keyphrases, resolved dates
   ("yesterday", "two weeks ago", "7 May 2023", anchored to the message's own
   time), an importance score, an exact and a near-duplicate hash.
4. **Extract slot facts** from first-person statements: `location = Berlin`,
   `job = backend engineer`, `allergy = peanuts`, `likes = hiking`. A new
   value for a single-valued slot *closes* the old one (`valid_to`,
   `closed_by`) instead of deleting it.
5. **Check for contradictions** against earlier memories and link any it
   finds (see [Facts and contradictions](facts-and-conflicts.md)).
6. Optionally, **embed it** if you configured an embedder.

No step calls a model, and none of them changes what was said.

## Dates

A memory read weeks later loses the moment it was said in: "I went to the
support group yesterday" doesn't say which day. Mem0 asks an LLM to rewrite
such facts with absolute dates. NoMem resolves them with rules
(`nomem.temporal`) against the message's own timestamp and shows the result
next to the original words in retrieved memories:

```text
- [8 May 2023] user: Caroline: I went to a LGBTQ support group yesterday (7 May 2023) ...
- [25 May 2023] user: Melanie: I ran a charity race last Sunday (Sunday 21 May 2023) ...
- [11 August 2023] user: Maria: I got a puppy two weeks ago (the week of 28 July 2023) ...
```

It covers "yesterday", "last Friday", "two weeks ago", "a few days ago",
"last weekend", "last August", "last summer", "next month", "earlier this
month", "in two weeks" and the like, plus short forms ("last Fri"), a day of
the month on its own ("my album dropped on the 11th"), "August last year",
and how long something has run ("I've had them for 3 years now (since about
2020)"). A weekday without "last" or "next" ("on Friday", "this Friday", or a
bare "See you Friday!") is resolved by the tense of its sentence: "I'll see
you on Friday" points forward, "I went camping on Friday" back, and a bare
weekday with no clear tense is left alone. The same rules feed the time index, so a
question about "August 2023" finds a turn that said "last August" in
September. Weeks are labelled against the day they were mentioned ("last
week (the week before 3 July 2023)"), not by their Monday, the way people
retell them. Expressions anchored to another event ("two days later") and
months named without a year ("in March") are not labelled: the anchor or
the year would be a guess. `m.dated_content` gives the labelled text of any
`Message`; `NoMem(resolve_dates=False)` shows memories exactly as stored.

## Read path

`mem.build_context(query=...)` assembles one prompt under a hard budget of
`max_tokens`, in priority order:

1. **Core**: your persona or rules, always first.
2. **Known facts**: current slot facts and pinned facts, the ones the query
   is about first. Uses at most `facts_ratio` (10%) of the budget.
3. **Retrieved memories**: the best matches for the query, each shown with
   its date and any conflict marker. They get `archival_ratio` (30%) of the
   remaining budget, and may stretch to `archival_max_ratio` (90%) for a
   direct match that does not fit, taking tokens from the oldest recent turns.
   An opt-in `archival_ratio="auto"` adjusts the initial slice for
   archive-heavy short-message queries (see [Configuration](configuration.md#query-aware-archival-allocation-opt-in)).
4. **Recent conversation**: newest first, as a contiguous window, until the
   budget runs out.
5. Optionally, an **extractive summary** of the turns that just fell out of
   the window (`summary_ratio`, off by default): the most informative
   sentences, quoted with dates, never paraphrased.

Unused budget rolls over: if no facts match, their share goes to the recent
window. The result is guaranteed to fit `max_tokens`. That invariant is
checked in 500 randomised trials in the stress benchmark, with 0 violations.

Without a `query`, `build_context()` is a budgeted sliding window plus the
facts card.

## Retrieval

Several rankers each propose candidates, and their scores are fused:
keyword and vector add their own scores, the others add a rank-based bonus:

| Ranker | Finds | Weight |
| --- | --- | --- |
| `keyword` | BM25 matches from FTS5 | 1.0 |
| `entity` | Messages sharing a named entity with the query (entities that appear everywhere are ignored) | 0.5 |
| `time` | Messages about a date the query mentions ("what did I do last May?") | 0.5 |
| `slot` | Messages that set a fact the query asks about ("what do I do for work?" finds `job`) | 0.5 |
| `vector` | Nearest neighbours by embedding, if an embedder is set | 1.0 |
| `context` | The turns either side of a strong hit, said in the same role | 0.35 |

An importance prior and a long-turn penalty re-order the fused list, near-duplicates are collapsed,
and `search_hits()` tells you which rankers found each result
(`matched by keyword#1, entity#1, slot#1`). See
[Retrieval and vectors](retrieval.md).

## Cross-session recall

By default a `NoMem` searches its own `session_id`. Pass `scope="user"` (to
`NoMem`, `MemoryService`, `MemoryToolkit` or `nomem serve`/`nomem mcp
--scope user`), or `scope=` per call to `search()` and `build_context()`, and
archival search reads every session of the same `user_id`:

```python
store = SQLiteStore("app.db")
monday = NoMem(user_id="alice", session_id="mon", db=store)
monday.add_user("Our flight to Lisbon leaves from gate 42.")

friday = NoMem(user_id="alice", session_id="fri", db=store, scope="user")
friday.build_context("which gate is the Lisbon flight?").text
# Relevant earlier context:
# - [3 March 2026, other session] user: Our flight to Lisbon leaves from gate 42.
```

What changes and what does not:

- Every ranker (keyword, entity, time, slot, vector) reads the whole user;
  it never reads another user.
- The recent window is still this session's conversation only.
- A memory from another session is marked `other session` next to its date,
  and `Message.session_id` (`session_id` in the HTTP/MCP JSON) says where it
  was said.
- Neighbouring-turn context never crosses a session boundary: the turn after
  a hit is taken from the hit's own session.
- `forget()` deletes by id across the user's sessions; `forget_session()`
  still clears one session.

Splitting LoCoMo and LongMemEval histories into one NoMem session per
source session and asking from a new, empty session with `scope="user"`
recalls as well as keeping everything in one session (see
[Benchmarks](benchmarks.md#cross-session-recall)).

## Transparency

Every decision `build_context()` makes produces a `LogEntry`: included,
dropped (and why), retrieved (and by which rankers), skipped as a duplicate of
the recent window, stretched, summarised. `result.explain()` prints them. If
the agent forgets something, you can see exactly where it fell out.
