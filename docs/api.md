# Python API

Everything below is importable from `nomem`.

## `NoMem`

The engine for one `user_id` and `session_id`. Constructor arguments are in
[Configuration](configuration.md).

### Writing

| Method | Returns | What it does |
| --- | --- | --- |
| `add(role, content, *, metadata=None, timestamp=None, caption=None)` | `Message` | Store a message verbatim, annotate it, extract facts, detect conflicts. `timestamp` is epoch seconds. `metadata={"speaker": "Name"}` attributes facts to a named speaker. `caption` (a string or list) describes something shared with the message, such as a photo's description, alt text or a file name: it is stored after the text as `[attached: ...]` so search finds it and the agent reads it, and kept in `metadata["captions"]`. |
| `add_user(content, **kw)` | `Message` | `add("user", ...)` |
| `add_assistant(content, **kw)` | `Message` | `add("assistant", ...)` |
| `remember(key, value)` | `None` | Pin a durable fact for this user. |
| `forget(message_ids, *, scrub=False)` | `int` | Delete messages (an id or a list) and everything derived from them. Facts they had replaced become current again. `scrub=True` also cleans the file (below). |
| `forget_session(*, scrub=False)` | `int` | Delete every message of this user and session. Pinned facts stay. |
| `erase_user()` | `dict` | Delete everything stored for this `user_id` in every session, pinned facts included, and scrub the file. Returns rows deleted per table. |

### Reading

| Method | Returns | What it does |
| --- | --- | --- |
| `build_context(query=None, *, scope=None)` | `ContextResult` | Assemble a prompt guaranteed to fit `max_tokens`. `scope="user"` retrieves from every session of the user; `None` uses the instance's `scope`. |
| `search(query, k=None, *, scope=None)` | `list[Message]` | Best `k` matches (default 5), best first. Each `Message` has a `session_id`. |
| `search_hits(query, k=None, *, scope=None)` | `list[Hit]` | The same, with scores and reasons. |
| `sessions()` | `list[str]` | This user's session ids that hold messages, oldest first. |
| `facts(subject=None)` | `list[dict]` | Current slot facts. |
| `fact_history()` | `list[dict]` | Every slot fact, including closed ones. |
| `conflicts(message_id=None)` | `list[dict]` | Linked pairs where a newer memory may change an older one. |
| `message_count()` | `int` | Messages in this session. |
| `log` | `list[LogEntry]` | Decisions from the last `build_context()`. |
| `close()` | `None` | Close the store, if this instance opened it. |

A fact dict has `id`, `user_id`, `subject`, `attribute`, `value`, `multi`,
`valid_from`, `valid_to`, `source_message_id` and `closed_by`. A conflict
dict has `older_id`, `newer_id`, `older`, `newer`, `older_at`, `newer_at`,
`kind` (`slot`, `frame` or `update`), `attribute`, `detail` and
`confidence`. Times are epoch seconds.

## Data classes

### `Message`

| Field | Type | |
| --- | --- | --- |
| `role` | `str` | `user`, `assistant`, `system` or `tool` |
| `content` | `str` | Exactly as stored |
| `id` | `int` | Row id |
| `created_at` | `float` | Epoch seconds |
| `tokens` | `int` | Cost under the instance's counter |
| `metadata` | `dict` | Whatever you passed |

`as_dict()` returns `{"role", "content"}`.

### `ContextResult`

| Field | | 
| --- | --- |
| `text` | The rendered prompt (`role: content` lines) |
| `messages` | `[{"role", "content"}]` for chat APIs |
| `tokens_used` | Tokens the context costs, never more than `max_tokens` |
| `max_tokens` | The budget it was built for |
| `log` | `list[LogEntry]` |

| Method | Returns |
| --- | --- |
| `explain(color=False)` | The budget gauge, the budget map and the log as a readable table |
| `usage()` | `{"core", "facts", "retrieved", "summary", "recent", "free"}` in tokens |
| `gauge(width=30, color=False)` | `▕█████████████████████████░░░░░▏ 286/300 tokens` |
| `budget_map(width=30, color=False)` | `◆●●●■■■■■■■■■■■■▪▪▪▪▪▪▪▪▪▪▪▪▪·` plus a legend with token counts |

`str(result)` is `text`.

### `LogEntry`

`action` (`core`, `facts`, `added`, `dropped`, `budget_exhausted`,
`retrieved`, `retrieval`, `skipped`, `summarized`), `tier` (`core`,
`working`, `archival`), `detail`, `tokens`, `budget_remaining`, `ref`.

### `Hit`

`message` (`Message`), `score` (`float`), `reasons` (`list[str]`, such as
`["keyword#1", "entity#2"]`).

## Configuration objects

- `RetrievalConfig`: ranker weights and priors. See
  [Configuration](configuration.md#retrievalconfig).
- `ConflictConfig`: contradiction detection. See
  [Configuration](configuration.md#conflictconfig).

## Token counters

| Class | Needs | |
| --- | --- | --- |
| `ScriptCounter(margin=1.1)` | nothing | Estimate per writing system (English words, digits, CJK and Indic characters, other alphabets, code symbols), raised 10%; leans high |
| `ApproxCounter(chars_per_token=4.0)` | nothing | 4 characters per token; about 15% off for English, far too low for CJK and Indic text |
| `OpenAICounter(model="gpt-4o")` | `tiktoken` | Exact and local |
| `AnthropicCounter(model=..., client=None)` | `anthropic` and an API key | Exact, one API call per count |
| `TokenCounter` | | Base class: implement `count(text) -> int`; `per_message_overhead` defaults to 4 |
| `default_counter()` | | `OpenAICounter` if `tiktoken` is installed and its encoding loads, else `ScriptCounter` (with a warning) |

## Embedders

`Embedder` (base: implement `encode(texts)`), `Model2VecEmbedder`,
`SentenceTransformerEmbedder`, `HashingEmbedder`. See
[Retrieval and vectors](retrieval.md#optional-vectors).

## Compactors

| Class | |
| --- | --- |
| `ExtractiveCompactor` | Default. Quotes the most informative sentences of dropped turns, with dates. Never paraphrases. |
| `NullCompactor` | No summary. |
| `Compactor` | Base class: implement `compact(messages, previous_summary="", *, max_tokens=None, counter=None) -> str`. |

The compactor only runs when `summary_ratio > 0`.

## Storage

`SQLiteStore(path=":memory:")`: one SQLite connection holding messages,
FTS5, annotations, vectors, facts and conflicts. Pass it as `db=` to share
one file between several `NoMem` instances. If your SQLite build lacks FTS5,
keyword search is disabled and everything else still works.

`PostgresStore(dsn, schema="nomem", vector=None)` (`pip install
"nomem-ai[postgres]"`): the same store on Postgres, with BM25 keyword search
in SQL and pgvector for vectors. A `postgresql://` URL passed as `db=` (or to
`MemoryService`, `nomem serve --db`, `nomem mcp --db`) opens one. See
[Postgres](postgres.md).

## Servers

- `MemoryService(db="nomem.db", *, max_tokens=3000, core="", embedder="none", **nomem_kwargs)`:
  many users and sessions over one store; methods `add`, `add_many`,
  `remember`, `context`, `search`, `facts`, `conflicts`, `stats`, `forget`,
  `clear`, `erase_user`, `close`.
  See [HTTP API and MCP](server.md#python-memoryservice).
- `nomem.http_api.serve(service, host, port, api_key=None)` and
  `nomem.http_api.make_handler(...)`.
- `nomem.mcp_server.build_server(service, user_id, session_id)` and
  `nomem.mcp_server.run(...)`.
