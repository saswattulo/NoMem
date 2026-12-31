<picture>
  <source media="(prefers-color-scheme: dark)" srcset="branding/logo/nomem-primary-dark.png">
  <img alt="NoMem" src="branding/logo/nomem-primary-light.png" width="480">
</picture>

# NoMem — Not Only Memory

LLM-free memory for agents.

A memory layer for agents with **no LLM anywhere in the pipeline**. NoMem
stores every message verbatim in SQLite, indexes it with deterministic rules,
and builds a context that is guaranteed to fit your token budget, with a log
of every decision. Writes take about 3 ms on disk and cost nothing.

**[Docs](https://saswattulo.github.io/NoMem/)** ·
**PyPI:** [`nomem-ai`](https://pypi.org/project/nomem-ai/) ·
[Benchmarks](https://saswattulo.github.io/NoMem/benchmarks/) · [NoMem vs Mem0](https://saswattulo.github.io/NoMem/comparison/) ·
[Design and research](https://saswattulo.github.io/NoMem/research/) ·
[What we tried and threw away](benchmarks/TRAJECTORY.md)

## Install

```bash
pip install nomem-ai               # core, zero dependencies
pip install "nomem-ai[embed]"      # optional vector ranker (Model2Vec, CPU)
pip install "nomem-ai[mcp]"        # MCP server (or run it with: uvx nomem-mcp)
pip install "nomem-ai[postgres]"   # Postgres store (pgvector optional) instead of SQLite
pip install "nomem-ai[langgraph]"  # or langchain, openai-agents, anthropic, llamaindex, crewai
```

The import name is still `nomem`.

CrewAI pins `openai<3` and recent OpenAI Agents SDK releases need `openai>=3`.
Installing both extras in one environment works, but pip falls back to an
older Agents SDK (0.20 as of December 2026); use separate environments if you
need the latest of both.

## Quickstart

```python
from nomem import NoMem

mem = NoMem(max_tokens=400, user_id="saswat", db="memory.db")

mem.add_user("I live in Pune and work as a backend engineer.")
mem.add_user("My flight to Tokyo leaves at 9am on Friday.")
mem.add_user("I moved to Bangalore last week!")
mem.add_user("Actually my flight got moved to 11am.")

ctx = mem.build_context(query="when is my flight, and where do I live now?")
print(ctx.text)       # always <= max_tokens
print(ctx.explain())  # what was kept, dropped or retrieved, and why
```

The context starts with a *Known facts* card (`location: Bangalore`, before
that Pune). In a longer history, older memories that match the query come
back with their dates, and the old flight time carries a `[CONFLICT: ...]`
marker pointing at the change. `mem.conflicts()` lists both pairs. All of it
comes from rules over what the user said.

SQLite is the default. To keep memory in Postgres (several processes or
machines sharing it), pass a URL instead of a path:
`NoMem(db="postgresql://app@db.example.com/app")`, or `nomem serve --db
postgresql://...`. Keyword search returns the same results as SQLite, and
pgvector runs vector search in the database when it is installed. See
[Postgres](https://saswattulo.github.io/NoMem/postgres/).

## Server, MCP and adapters

```bash
nomem serve --db memory.db                                   # HTTP API on :8420
claude mcp add nomem -- uvx nomem-mcp                         # MCP for Claude Code
nomem inspect --db memory.db                                 # read-only browser UI on :8421
```

```python
from nomem import MemoryService
from nomem.integrations.openai_agents import NoMemSession

svc = MemoryService("memory.db")
session = NoMemSession(svc, "chat-42", user_id="saswat")  # Runner.run(agent, text, session=session)
```

Adapters exist for the Claude API, OpenAI Agents SDK, LangChain, LangGraph,
LlamaIndex and CrewAI. See [Framework adapters](https://saswattulo.github.io/NoMem/frameworks/) and
[HTTP API and MCP](https://saswattulo.github.io/NoMem/server/).

From JS/TS, use [`nomem-sdk`](packages/nomem-sdk) against `nomem serve`:

```ts
import { NoMemClient } from "nomem-sdk";

const nomem = new NoMemClient({ baseUrl: "http://localhost:8420", userId: "u1" });
await nomem.addMessage("I live in Pune.");
const ctx = await nomem.context({ query: "where do I live?" });
```

### Docker

```bash
docker run -p 8420:8420 -v nomem-data:/data -e NOMEM_API_KEY=changeme \
  ghcr.io/saswattulo/nomem:latest
```

or `NOMEM_API_KEY=changeme docker compose up` from a checkout (compose
refuses to start without it). The container always binds `0.0.0.0` inside
its network namespace so the published port works, which nomem now treats
as a non-loopback bind: it refuses to start with no key configured, so
`-e NOMEM_API_KEY=...` is required, not just recommended once you leave
localhost. For a local-only try without a key, add `--allow-insecure` to the
command instead, e.g.
`docker run -p 8420:8420 ghcr.io/saswattulo/nomem:latest serve --host 0.0.0.0 --port 8420 --allow-insecure`.
The image stores its SQLite file in `/data` (override with `NOMEM_DB`) and
defaults to `nomem serve`; pass a different command to run the MCP server
instead, e.g.
`docker run -v nomem-data:/data ghcr.io/saswattulo/nomem:latest mcp --transport stdio`.

## Results

Answer accuracy with gpt-4o-mini as reader and judge and a 1,000-token context.
The LLM is in the benchmark only; NoMem itself makes no LLM calls.

![Answer accuracy on LoCoMo and LongMemEval: NoMem search 75.4 and 76.0, NoMem build_context 74.9 and 74.2, Mem0 OSS infer=True 69.4 on LoCoMo, Mem0 OSS infer=False 60.9 and 70.4, no memory 3.1 and 9.2](https://raw.githubusercontent.com/saswattulo/NoMem/main/docs/assets/results.svg)

| System | LLM calls to store | LoCoMo J (1,540 q) | LongMemEval (500 q) |
| --- | --- | --- | --- |
| **NoMem** search, packed | none | **75.4** (73.2-77.5) | **76.0** (72.2-79.6) |
| **NoMem** `build_context()` | none | 74.9 (72.7-77.1) | 74.2 |
| Mem0 OSS, `infer=True` (its normal LLM pipeline) | 1 per `add` (3,011 calls, $2.34) | 69.4 (67.1-71.8) | not run (~$210) |
| Mem0 OSS, `infer=False` (raw turns, no LLM) | none | 60.9 (58.4-63.4) | 70.4 (66.4-74.4) |
| No memory | none | 3.1 | 9.2 |

gpt-4o-mini answers and judges, 1,000-token context, one run at temperature 0.
Ranges are 95% intervals from a paired bootstrap over questions
(`benchmarks/bootstrap_ci.py`). On LoCoMo, NoMem search leads Mem0 `infer=True`
by 6.0 points (+3.7 to +8.4) and `build_context()` by 5.5 (+3.1 to +7.9). By
question type, NoMem's single-hop lead is clear (+10.8, +7.8 to +13.9);
multi-hop, temporal and open-domain are within noise. On LongMemEval the
comparison is against Mem0 without its LLM only: +5.6 (+1.8 to +9.6). NoMem
0.6.0, with the robustness PRs through #50 (Unicode normalization, negation-
aware slots, contradiction rules, thread safety/WAL, server tenancy, fuzz/
stress fixes), `mem0ai` 2.2.1; NoMem rows measured 2026-12-12, Mem0
`infer=True` 2026-11-30.

**Opt-in, larger budget:** a 2026-12-21 sweep found 4,000-token budget /
200-deep retrieval the best config on LoCoMo (78.5 J) — plain `NoMem()`
keeps the 1,000-token default above. `NoMem.deep_retrieval()` ships that
config plus `archival_ratio="auto"`, which wasn't part of the sweep;
scored on its own on 2026-12-26, the preset gets 77.92 J — essentially
flat vs. the 78.5 above. Details in
[Benchmarks](https://saswattulo.github.io/NoMem/benchmarks/#opt-in-larger-budget-deeper-retrieval).

| Scaling, one user with 100,000 messages | Before the scaling fixes | Current |
| --- | --- | --- |
| `search(k=10)` p50 / p95 | 93 / 202 ms | **34 / 59 ms** |
| `build_context()` p50 / p95 | 215 / 342 ms | **55 / 78 ms** |
| Peak RSS of a reading process | 1,310 MB | **252 MB** |

Details in [Design and research](https://saswattulo.github.io/NoMem/research/#results),
[Benchmarks](https://saswattulo.github.io/NoMem/benchmarks/),
[NoMem vs Mem0](https://saswattulo.github.io/NoMem/comparison/) and
[Scaling](https://saswattulo.github.io/NoMem/scaling/). The chart is drawn by
`benchmarks/make_results_chart.py`.

## Development

```bash
pip install -e ".[dev]"
pytest
python benchmarks/run_all.py   # retrieval and stress benchmarks, no LLM
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the code map, the complexity
check and what a pull request needs.

## License

[Apache-2.0](LICENSE)
