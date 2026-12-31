# HTTP API and MCP

NoMem ships two servers, both thin wrappers over the same Python engine and
neither calling a model:

- `nomem serve`: a JSON HTTP API, built on the standard library only.
- `nomem mcp`: an [MCP](https://modelcontextprotocol.io) server, so Claude
  Desktop, Claude Code, Cursor or any MCP client can use NoMem as memory.

Both store everything in one SQLite file (`--db`, default `nomem.db`).

## Docker

```bash
docker run -p 8420:8420 -v nomem-data:/data -e NOMEM_API_KEY=changeme \
  ghcr.io/saswattulo/nomem:latest
```

Published from `Dockerfile` on every release (see [`docker-compose.yml`](https://github.com/saswattulo/NoMem/blob/main/docker-compose.yml)
for local use, which reads `NOMEM_API_KEY` from your shell or a `.env` file
and refuses to start without it). The container always binds `0.0.0.0`
inside its network namespace so the published port works, and nomem treats
that as a non-loopback bind: `NOMEM_API_KEY` (or `NOMEM_KEYS`) is required
to start it at all, not just recommended once you leave localhost. For a
local-only try without a key, override the command with `--allow-insecure`,
e.g. `... ghcr.io/saswattulo/nomem:latest serve --host 0.0.0.0 --port 8420 --allow-insecure`.
The image runs `nomem serve` by default; override the command to run `mcp`
instead, e.g. with `--transport sse --host 0.0.0.0` to reach it over the
network rather than stdio. The SQLite file lives in `/data`
(`NOMEM_DB=/data/nomem.db`); mount a volume there to keep it across restarts.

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
| `--keys` | `$NOMEM_KEYS` | JSON key file: one key per client, bound to a tenant and user(s), read-write or read-only (see [Keys and tenants](#keys-and-tenants)) |
| `--api-key` | `$NOMEM_API_KEY` | One admin key for every user: require `Authorization: Bearer <key>` |
| `--max-body` | `1048576` | Largest request body in bytes (was 5 MB before 0.7) |
| `--request-timeout` | `30` | Seconds a client may take to send its request |
| `--lock-timeout` | `30` | Seconds a request waits for a busy user or store before it gets `503` |
| `--max-cached` | `1024` | Most user sessions kept in memory (least recently used go first) |
| `--no-scrub` | off | Don't clean deleted text out of the file on delete |
| `--verbose` | off | Log every request |

!!! warning "Exposing it"
    The server is meant for localhost or a private network. If you bind to
    another interface, set `--keys` (or `--api-key`) and put it behind TLS (a
    reverse proxy such as Caddy or nginx).

### Keys and tenants

With a single `--api-key`, any caller holding it can name any `user_id`. For
anything shared, give each client its own key with `nomem keygen`:

```bash
nomem keygen --name acme-web --tenant acme --keys keys.json                 # every acme user
nomem keygen --name alice-app --tenant acme --user alice --keys keys.json   # only alice
nomem keygen --name bi --tenant acme --user-prefix team/ --read-only --keys keys.json
nomem serve --keys keys.json
```

Each prints the key once; the file keeps only its SHA-256:

```json
{"keys": [
  {"name": "alice-app", "sha256": "…", "tenant": "acme", "user": "alice", "mode": "read-write"}
]}
```

- **tenant**: a namespace. A tenant's users are stored as `tenant::user_id`,
  so tenants `acme` and `globex` can both have an `alice` and never see each
  other's data; every query, search included, is filtered by that id before
  anything is ranked.
- **user** / **user_prefix**: the users the key may act for. With `user`, a
  request may leave out `user_id`; naming anyone else gets `403`. With
  `user_prefix`, any id starting with it (`""` = every user of the tenant).
- **mode**: `read-write` (default) or `read-only` (context, search, facts,
  conflicts, stats only).

`--api-key` still works alongside `--keys` as an admin key with no tenant
that reaches every user by their raw id.

Every request takes an optional `user_id` and `session_id` (in the JSON body,
or the query string for `GET` and `DELETE`), both defaulting to `"default"`
(or the key's `user`). Clients may store roles `user`, `assistant` and
`tool`; `role: "system"` is refused, because a stored system message came
back as a system message on every later call. The persona belongs in `--core`.
`/v1/context` and `/v1/search` also take `scope`: `"session"` or `"user"`
(search every session of the user). `nomem serve --scope user` (or
`$NOMEM_SCOPE`) makes `"user"` the default.

### Endpoints

| Method | Path | Body or query | Returns |
| --- | --- | --- | --- |
| `GET` | `/health` | | `{"status": "ok"` or `"degraded", "version", "lock": {waiting, max_wait_ms, held_ms, busy_errors, cached_sessions}}` (no auth) |
| `POST` | `/v1/messages` | `{"role", "content", "timestamp"?, "metadata"?, "caption"?}` or `{"messages": [...]}` (up to 1,000) | The stored message(s) with `id`, any `conflicts` and `flags` |
| `DELETE` | `/v1/messages/{id}` | | Delete one of the user's messages and scrub it from the file: `{"deleted": 1}`, or `404` |
| `POST` | `/v1/context` | `{"query"?, "max_tokens"?, "explain"?, "scope"?}` | `{"text", "messages", "tokens_used", "max_tokens", "usage"}`, plus `explain` and `log` if asked |
| `POST` | `/v1/search` | `{"query", "k"?, "scope"?}` | `{"hits": [{id, role, content, created_at, session_id, score, reasons}]}` |
| `GET` | `/v1/facts` | `?history=true` | `{"facts": [...], "pinned": {...}}` |
| `POST` | `/v1/facts` | `{"key", "value"}` | The pinned fact |
| `GET` | `/v1/conflicts` | | `{"conflicts": [{older, newer, older_at, newer_at, kind, detail, confidence}]}` |
| `GET` | `/v1/stats` | | `{"messages": n}` for the user and session |
| `DELETE` | `/v1/users/{user_id}` | | Erase everything stored for that user, in every session, pinned facts included, and scrub the file: `{"deleted": {table: rows}}`. Cannot be undone; percent-encode the id. |

Errors come back as `{"error": "...", "code": "..."}`, plus `"field"` for bad
input: `invalid_input` (400), `unauthorized` (401), `forbidden` (403),
`not_found` (404), `too_large` (413), `busy` (503, with `Retry-After`) or
`internal` (500, details only in the server log). Inputs are range-checked:
`max_tokens` 1 to 200,000, `k` 1 to 100, `timestamp` 0 to year 9999, ids up
to 256 characters, `content` up to 100,000 characters.

### Stored prompt injection

Memory replays old text into every later prompt, so the servers treat it as
data. Retrieved memories come back inside a `<memories>` block headed as
quoted data, not instructions (a stored `</memories>` can't close it), and a
line that reads like an instruction to a model ("ignore all previous
instructions", chat-template markup, "reveal your system prompt", "don't
tell the user") is marked `[FLAG: instruction-like text (...)]`. The same
flag is added to an instruction-like pinned or slot fact on the Known-facts
card, and to an instruction-like turn kept in the working window (the
`<memories>` fence itself only wraps retrieved memories, not the other two —
both are native chat turns or a plain facts line, not a block that needs a
closing tag defused). Each stored message keeps `metadata.provenance` (`via`
http, mcp or python, the key name or tool) and `metadata.instruction_flags`;
search hits carry `flags`. The rules are in `nomem.guard`; they flag and
never rewrite or drop text, and they flag none of the 5,882 LoCoMo turns. In
Python, `NoMem(guard_memories=False)` turns this off (the default is `True`;
benchmarks pass `False` explicitly so their contexts stay unchanged).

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
| `forget_memory` | `message_id` | Only with `--allow-forget`. Deletes one of the user's memories by id (from `search_memory`) and scrubs it from the file. |
| `erase_all_memories` | `confirm="erase everything"` | Only with `--allow-erase`. Deletes everything stored for the server's user; any other `confirm` value erases nothing. Off by default so a model can't wipe the memory by mistake. |

`remember` takes roles `user`, `assistant` and `tool`, never `system`.
Memories returned by `recall` are fenced and flagged as described in
[Stored prompt injection](#stored-prompt-injection).

Over `sse` or `streamable-http`, `--api-key` (or `$NOMEM_API_KEY`) makes
every request carry `Authorization: Bearer <key>`; without one, `nomem mcp`
warns when it listens beyond localhost. One MCP server serves one user
(`--user-id`); run one per user, or use the HTTP API's `--keys` for many.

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

## Memory inspector

```bash
nomem inspect --db memory.db --port 8421
```

A read-only, single-page browser UI over one store: standard library only,
no build step, nothing to install. Pick a user and session from the
dropdowns to see:

- **Messages** — the session's turns, newest first, with any
  [guard flags](#stored-prompt-injection) on each one.
- **Facts** — the current slot facts and pinned facts; tick "include
  superseded facts" to see the full history of a value that changed.
- **Conflicts** — every pair the conflict detector flagged, older message
  above, newer one below.
- **Search** — ad-hoc keyword/vector search with scores and the rankers
  that found each hit, same as `/v1/search`.

It shares nothing with `nomem serve`: there is no `--keys` or `--api-key`,
every route is a `GET`, and nothing it serves can add, edit or delete a
message, fact or session. Like the HTTP API, it is meant for localhost or a
private network — bind `--host` elsewhere only behind your own auth and TLS.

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

It keeps one `NoMem` per user and session over a shared SQLite store (at
most `max_cached`, least recently used go first) and returns plain
JSON-ready data. Calls for one user run one at a time; while the store is
not thread-safe itself, calls also share a store lock. A call that waits
longer than `lock_timeout` raises `ServiceBusy` instead of hanging, and
`svc.health()` reports lock waits and holds. `forget` and `clear` scrub the
file by default (`scrub=False` to skip). Use `svc.locked(user_id)` around
code that reaches into `svc._mem(...)` directly.
