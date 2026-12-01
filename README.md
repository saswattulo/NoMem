# NoMem — Not Only Memory

```text
┏┓╻┏━┓┏┳┓┏━╸┏┳┓
┃┗┫┃ ┃┃┃┃┣╸ ┃┃┃
╹ ╹┗━┛╹ ╹┗━╸╹ ╹
▀▀▀▀▀▀▀▀▀▀▀▀▔▔▔ LLM-free memory for agents
```

A memory layer for agents with **no LLM anywhere in the pipeline**. NoMem
stores every message verbatim in SQLite, indexes it with deterministic rules,
and builds a context that is guaranteed to fit your token budget, with a log
of every decision. Writes take under a millisecond and cost nothing.

**[Docs](https://saswattulo.github.io/NoMem/)** ·
**PyPI:** [`nomem-ai`](https://pypi.org/project/nomem-ai/) ·
[Benchmarks](https://saswattulo.github.io/NoMem/benchmarks/) · [NoMem vs Mem0](https://saswattulo.github.io/NoMem/comparison/) ·
[Design and research](https://saswattulo.github.io/NoMem/research/)

## Install

```bash
pip install nomem-ai               # core, zero dependencies
pip install "nomem-ai[embed]"      # optional vector ranker (Model2Vec, CPU)
pip install "nomem-ai[mcp]"        # MCP server
pip install "nomem-ai[langgraph]"  # or langchain, openai-agents, anthropic, llamaindex, crewai
```

The import name is still `nomem`.

## Quickstart

```python
from nomem import NoMem

mem = NoMem(max_tokens=300, user_id="saswat", db="memory.db")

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

## Server, MCP and adapters

```bash
nomem serve --db memory.db                                   # HTTP API on :8420
claude mcp add nomem -- nomem mcp --db ~/.nomem/memory.db    # MCP for Claude Code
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

## Results

Answer accuracy with gpt-4o-mini as reader and judge and a 1,000-token context.
The LLM is in the benchmark only; NoMem itself makes no LLM calls.

![Answer accuracy on LoCoMo and LongMemEval: NoMem search 73.3 and 76.0, NoMem build_context 72.0 and 74.2, Mem0 OSS infer=True 69.4 on LoCoMo, Mem0 OSS infer=False 60.9 and 70.4, no memory 3.3 and 9.2](https://raw.githubusercontent.com/saswattulo/NoMem/main/docs/assets/results.svg)

| System | LLM calls to store | LoCoMo (1,540 q) | LongMemEval (500 q) |
| --- | --- | --- | --- |
| **NoMem** search, packed | none | **73.3** | **76.0** |
| **NoMem** `build_context()` | none | 72.0 | 74.2 |
| Mem0 OSS, `infer=True` (LLM fact extraction) | 3,011 calls, $2.34 | 69.4 | not run (~$210) |
| Mem0 OSS, `infer=False` (raw turns) | none | 60.9 | 70.4 |
| No memory | none | 3.3 | 9.2 |

On LoCoMo by question type, NoMem leads Mem0 (`infer=True`) on single-hop
(80.7 vs 73.8) and multi-hop (58.5 vs 56.4); Mem0 leads on temporal
(75.4 vs 74.8) and open-domain (49.0 vs 45.8).

| Scaling, one user with 100,000 messages | Before (v0.3) | Now |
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
