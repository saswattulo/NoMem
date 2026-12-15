# nomem-sdk

A thin JS/TS client for [NoMem](https://github.com/saswattulo/NoMem)'s HTTP
API: LLM-free, local, token-budgeted memory for agents. It's a typed wrapper
around a running `nomem serve` instance — no retrieval logic lives here, all
of it stays in the Python server.

## Install

```bash
npm install nomem-sdk
```

## Quick start

Start a server somewhere (see [docs/server.md](https://github.com/saswattulo/NoMem/blob/main/docs/server.md)):

```bash
pip install nomem-ai
nomem serve --db memory.db --port 8420
```

Then talk to it:

```ts
import { NoMemClient } from "nomem-sdk";

const nomem = new NoMemClient({ baseUrl: "http://localhost:8420", userId: "u1" });

await nomem.addMessage("I live in Pune.");

const ctx = await nomem.context({ query: "where do I live?" });
console.log(ctx.text);
// system: Known facts:
// - lives_in: Pune (since 15 December 2026)
// user: I live in Pune.
```

Drop `ctx.text` straight into your next LLM call as a system or context
message.

## Client

```ts
new NoMemClient({
  baseUrl: "http://localhost:8420", // required
  apiKey: "...",                    // optional: admin --api-key or a nomem keygen key
  userId: "u1",                     // default user_id for every call
  sessionId: "chat-1",              // default session_id (server default: "default")
  scope: "user",                    // default scope for context()/search()
  timeoutMs: 30_000,                // abort a call after this long
  fetch: myFetch,                   // override global fetch (e.g. undici, tests)
});
```

Every method accepts a per-call `{ userId, sessionId }` to override the
client's defaults, so one client can serve several users or sessions.

## Methods

| Method | HTTP | Returns |
| --- | --- | --- |
| `health()` | `GET /health` | `{ status, version, lock }` |
| `addMessage(content, options?)` | `POST /v1/messages` | the stored message, with `id` and any `conflicts`/`flags` |
| `addMessages(messages, scope?)` | `POST /v1/messages` (batch) | `{ messages }` |
| `forgetMessage(id, scope?)` | `DELETE /v1/messages/{id}` | `{ deleted: 1 }` |
| `context(options?)` | `POST /v1/context` | `{ text, messages, tokens_used, max_tokens, usage }` |
| `search(query, options?)` | `POST /v1/search` | `SearchHit[]` |
| `facts(options?)` | `GET /v1/facts` | `{ facts, pinned }` |
| `pinFact(key, value, scope?)` | `POST /v1/facts` | the pinned fact |
| `conflicts(scope?)` | `GET /v1/conflicts` | `Conflict[]` |
| `stats(scope?)` | `GET /v1/stats` | `{ messages, user_id }` |
| `eraseUser(userId?)` | `DELETE /v1/users/{id}` | `{ deleted: {...} }` — cannot be undone |

Full endpoint semantics (auth, tenants, scopes, limits, the stored-prompt-injection
guard) are documented once, in
[docs/server.md](https://github.com/saswattulo/NoMem/blob/main/docs/server.md) —
this README only covers the client.

### Example: searching and listing facts

```ts
const hits = await nomem.search("favourite colour", { k: 5 });
for (const hit of hits) console.log(hit.score, hit.content);

const { pinned } = await nomem.facts({ history: true });
```

### Errors

A non-2xx response throws `NoMemError`, with the same `status`, `code` and
(for bad input) `field` the server returns:

```ts
import { NoMemError } from "nomem-sdk";

try {
  await nomem.addMessage("hi", { role: "system" as never }); // refused
} catch (err) {
  if (err instanceof NoMemError) {
    console.error(err.status, err.code, err.field, err.message);
  }
}
```

## Multi-tenant keys

If the server was started with `--keys` (see `nomem keygen` in
docs/server.md), pass that client's key as `apiKey`; it already knows which
tenant and user(s) it may act for, so `userId` just needs to match what the
key allows.

## Development

```bash
npm install
npm run build       # tsc -> dist/
npm run typecheck
NOMEM_CMD=nomem npm test   # spawns a real `nomem serve` for the test run
```

`NOMEM_CMD` defaults to `nomem` on `PATH`; point it at a venv's binary (e.g.
`NOMEM_CMD=/path/to/venv/bin/nomem`) if that's where it's installed.

## License

Apache-2.0, same as the rest of NoMem.
