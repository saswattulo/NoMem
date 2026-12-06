# nomem-mcp

<!-- mcp-name: io.github.saswattulo/nomem -->

[NoMem](https://github.com/saswattulo/NoMem) as an MCP server: long-term memory
for Claude Desktop, Claude Code, Cursor, VS Code, Windsurf or any MCP client.
It runs locally, keeps everything in one SQLite file, and calls no language
model: storing a memory costs nothing and takes milliseconds.

This package is a thin launcher. The code is in
[`nomem-ai`](https://pypi.org/project/nomem-ai/).

## Run it

```bash
uvx nomem-mcp
```

Memory goes to `~/.nomem/memory.db` unless you pass `--db <path>` or set
`NOMEM_DB`.

### Claude Code

```bash
claude mcp add nomem -- uvx nomem-mcp
```

### Claude Desktop, Cursor, Windsurf and other JSON configs

```json
{
  "mcpServers": {
    "nomem": { "command": "uvx", "args": ["nomem-mcp"] }
  }
}
```

### VS Code

```bash
code --add-mcp '{"name":"nomem","command":"uvx","args":["nomem-mcp"]}'
```

## Tools

| Tool | What it does |
|---|---|
| `remember` | Store a message or fact verbatim. |
| `recall` | Memory relevant to a question, as dated text within a token budget. |
| `search_memory` | The best matching memories, with scores and why each matched. |
| `list_facts` | Facts NoMem extracted (location, job, likes ...) and pinned facts. |
| `pin_fact` | Pin a durable fact shown in every recall. |
| `list_conflicts` | Pairs of memories where a newer one changes an older one. |
| `erase_all_memories` | Only with `--allow-erase`. Deletes all of this user's memory. |

## Options

| Flag | Env var | Default |
|---|---|---|
| `--db` | `NOMEM_DB` | `~/.nomem/memory.db` |
| `--user-id` | `NOMEM_USER_ID` | `default` |
| `--session-id` | `NOMEM_SESSION_ID` | `default` |
| `--scope` (`session` or `user`) | `NOMEM_SCOPE` | `session` |
| `--embedder` (`none`, `model2vec`, `hashing`) | `NOMEM_EMBEDDER` | `none` |
| `--max-tokens` | | `3000` |
| `--allow-erase` | | off |

`--embedder model2vec` adds a small static embedding model (no GPU, no API).
It needs the extra: `uvx --from "nomem-mcp[embed]" nomem-mcp --embedder model2vec`.

Full docs: <https://saswattulo.github.io/NoMem/server/>
