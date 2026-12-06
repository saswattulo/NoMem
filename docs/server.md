# HTTP API and MCP

NoMem ships two servers, both thin wrappers over the same Python engine and
neither calling a model:

- `nomem serve`: a JSON HTTP API, built on the standard library only.
- `nomem mcp`: an [MCP](https://modelcontextprotocol.io) server, so Claude
  Desktop, Claude Code, Cursor or any MCP client can use NoMem as memory.

Both store everything in one SQLite file (`--db`, default `nomem.db`).

## HTTP API

```bash
pip install nomem-ai
nomem serve --db memory.db --port 8420
```

| Flag | Default | What it does |
| --- | --- | --- |
| `--db` | `nomem.db` (or `$NOMEM_DB`) | SQLite file |
| `--host` | `127.0.0.1` | Interface to listen on |
| `--port` | `8420` | Port |
| `--max-tokens` | `3000` | Default context budget (each request can override it) |
| `--core` | empty | Persona or rules placed first in every context |
| `--embedder` | `none` | `model2vec` (needs `nomem-ai[embed]`) or `hashing` |
| `--rerank` | off | Rerank the top 50 matches with a small cross-encoder (needs `nomem-ai[rerank]`, about 190 ms per query). Or set `$NOMEM_RERANK`. |
| `--api-key` | `$NOMEM_API_KEY` | Require `Authorization: Bearer <key>` |
| `--verbose` | off | Log every request |

!!! warning "Exposing it"
    The server is meant for localhost or a private network. If you bind to
    another interface, set `--api-key` and put it behind TLS (a reverse proxy
    such as Caddy or nginx).

Every request takes an optional `user_id` and `session_id` (in the JSON body,
or the query string for `GET`), both defaulting to `"default"`.
`/v1/context` and `/v1/search` also take `scope`: `"session"` or `"user"`
(search every session of the user). `nomem serve --scope user` (or
`$NOMEM_SCOPE`) makes `"user"` the default.

### Endpoints

| Method | Path | Body or query | Returns |
| --- | --- | --- | --- |
| `GET` | `/health` | | `{"status": "ok", "version": "0.5.0"}` (no auth) |
| `POST` | `/v1/messages` | `{"role", "content", "timestamp"?, "metadata"?, "caption"?}` or `{"messages": [...]}` | The stored message(s) with `id` and any `conflicts` |
| `POST` | `/v1/context` | `{"query"?, "max_tokens"?, "explain"?, "scope"?}` | `{"text", "messages", "tokens_used", "max_tokens", "usage"}`, plus `explain` and `log` if asked |
| `POST` | `/v1/search` | `{"query", "k"?, "scope"?}` | `{"hits": [{id, role, content, created_at, session_id, score, reasons}]}` |
| `GET` | `/v1/facts` | `?history=true` | `{"facts": [...], "pinned": {...}}` |
| `POST` | `/v1/facts` | `{"key", "value"}` | The pinned fact |
| `GET` | `/v1/conflicts` | | `{"conflicts": [{older, newer, older_at, newer_at, kind, detail, confidence}]}` |
| `GET` | `/v1/stats` | | `{"messages": n}` for the user and session |
| `DELETE` | `/v1/users/{user_id}` | | Erase everything stored for that user, in every session, pinned facts included, and scrub the file: `{"deleted": {table: rows}}`. Cannot be undone; percent-encode the id. |

Errors come back as `{"error": "..."}` with status 400, 401, 404 or 413.

### Example

```bash
curl -s localhost:8420/v1/messages -d '{"user_id": "saswat", "content": "I am allergic to peanuts."}'

curl -s localhost:8420/v1/context \
  -d '{"user_id": "saswat", "query": "what am I allergic to?", "max_tokens": 500}'
```

```json
{
  "text": "system: Known facts:\n- allergy: peanuts (since 28 November 2026)\nuser: I am allergic to peanuts.",
  "messages": [
    {"role": "system", "content": "Known facts:\n- allergy: peanuts (since 28 November 2026)"},
    {"role": "user", "content": "I am allergic to peanuts."}
  ],
  "tokens_used": 31,
  "max_tokens": 500,
  "usage": {"core": 0, "facts": 19, "retrieved": 0, "summary": 0, "recent": 12, "free": 469}
}
```

From Python, any HTTP client works:

```python
import requests

base = "http://localhost:8420"
requests.post(f"{base}/v1/messages", json={"user_id": "u1", "content": "I live in Pune."})
ctx = requests.post(f"{base}/v1/context", json={"user_id": "u1", "query": "where do I live?"}).json()
print(ctx["text"])
```

## MCP server

One line, no install step, with [uv](https://docs.astral.sh/uv/):

```bash
uvx nomem-mcp
```

`nomem-mcp` is a thin launcher package for `nomem-ai[mcp]`; memory goes to
`~/.nomem/memory.db` unless you pass `--db` or set `$NOMEM_DB`. It is also
listed in the [MCP Registry](https://registry.modelcontextprotocol.io) as
`io.github.saswattulo/nomem`.

!!! note
    `nomem-mcp` needs NoMem 0.5.0 or later. On 0.4.0, use `pip install "nomem-ai[mcp]"` and `nomem mcp --db <path>`, which
    takes the same flags.

It speaks stdio by default; `--transport streamable-http` (or `sse`) with
`--host` and `--port` serves it over HTTP instead. `--user-id` and
`--session-id` (or `$NOMEM_USER_ID`, `$NOMEM_SESSION_ID`) pick whose memory
it is. Add `--scope user` (or `$NOMEM_SCOPE=user`) so `recall` and
`search_memory` read every session of that user, for example when each chat
gets its own `--session-id`. `--embedder model2vec` adds the small static
embedding ranker; it needs the extra:
`uvx --from "nomem-mcp[embed]" nomem-mcp --embedder model2vec`.

`nomem mcp` (from `pip install "nomem-ai[mcp]"`) is the same server; its
`--db` defaults to `nomem.db` in the working folder. Both expand `~` in
`--db` and create the folder.

### Tools

| Tool | Arguments | What it does |
| --- | --- | --- |
| `remember` | `content`, `role="user"`, `caption=""` | Store text verbatim; returns its id and any conflicts it created |
| `recall` | `query`, `max_tokens=1500` | Dated, budgeted memory for a question, as text |
| `search_memory` | `query`, `k=5` | Ranked hits with scores and the rankers that found them |
| `list_facts` | `history=False` | Extracted and pinned facts |
| `pin_fact` | `key`, `value` | Pin a durable fact |
| `list_conflicts` | | Memories a newer one has changed, with both dates |
| `erase_all_memories` | `confirm="erase everything"` | Only with `--allow-erase`. Deletes everything stored for the server's user; any other `confirm` value erases nothing. Off by default so a model can't wipe the memory by mistake. |

The server also sends instructions telling the model to `remember` things
worth keeping and to `recall` before answering questions about the past.

### Claude Code

```bash
claude mcp add nomem -- uvx nomem-mcp
```

Add `--scope user` after `claude mcp add` to have it in every project.

### Claude Desktop, Cursor, Windsurf

Claude Desktop: `claude_desktop_config.json` (Settings, Developer, Edit
Config). Cursor: `~/.cursor/mcp.json`. Windsurf:
`~/.codeium/windsurf/mcp_config.json`. The entry is the same:

```json
{
  "mcpServers": {
    "nomem": { "command": "uvx", "args": ["nomem-mcp"] }
  }
}
```

Pass flags in `args`, for example
`["nomem-mcp", "--db", "~/notes/memory.db", "--scope", "user"]`. If the
client can't find `uvx`, use its full path from `which uvx`.

### VS Code

```bash
code --add-mcp '{"name":"nomem","command":"uvx","args":["nomem-mcp"]}'
```

### Other clients

Any client that launches a stdio MCP server works with `uvx nomem-mcp`, or
`nomem mcp --db <path>` from a `pip install "nomem-ai[mcp]"`.

## Python: `MemoryService`

Both servers are built on `MemoryService`, which you can use directly to
serve many users from one process, for example inside your own FastAPI or
Flask app:

```python
from nomem import MemoryService

svc = MemoryService("app.db", max_tokens=2000, embedder="none")
svc.add("I moved to Bangalore.", user_id="u1", session_id="chat-7")
svc.context("where do I live?", user_id="u1", session_id="chat-7")   # dict
svc.search("Bangalore", user_id="u1", session_id="chat-7", k=5)       # list of dicts
svc.facts(user_id="u1")
svc.conflicts(user_id="u1")
```

It keeps one `NoMem` per user and session over a shared SQLite store, takes
a lock around every call, and returns plain JSON-ready data.
