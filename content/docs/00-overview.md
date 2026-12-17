# NoMem, for agents writing about it

This folder is source material for AI agents drafting blog posts, LinkedIn
posts, Discord/Reddit write-ups and similar content about NoMem. It is not
the project's user documentation (that lives in `docs/`, published at
<https://saswattulo.github.io/NoMem/>) and it is not marketing copy. It is a
technical account of what NoMem is, how it works, and what has been
measured, with citations to the code and to the canonical numbers, so a
writing agent can draw on it without re-deriving or guessing anything.

## What NoMem is, in one paragraph

NoMem (PyPI package `nomem-ai`, repository `github.com/saswattulo/NoMem`,
Apache-2.0) is a memory layer for AI agents that makes **no LLM calls
anywhere in its own pipeline**. Where Mem0, Zep and similar tools send every
new message to an LLM to extract and merge "facts", NoMem stores what was
actually said, verbatim, and uses classical information retrieval — keyword
search (BM25/FTS5), an optional small embedding model, rule-based date and
contradiction detection, and an optional small cross-encoder reranker — to
decide what to show an agent's model at read time. On LoCoMo and
LongMemEval, two long-conversation question-answering benchmarks, this
scores ahead of Mem0 running its own LLM pipeline, at a small fraction of
the latency and cost. See [04-benchmarks.md](04-benchmarks.md) for the
numbers and how they were measured.

## Who NoMem is for

Primarily: builders of AI agents and chatbots who want conversational
memory without a per-message LLM bill or latency, people building on MCP
clients (Claude Code, Claude Desktop, Cursor) who want a local memory
server, and teams with data-residency or privacy constraints who cannot
send every user message to a third-party LLM (NoMem runs fully locally, in
one SQLite file, with a real per-user erasure path).

## How to read this folder

Read the files in order if you're building a blog series; jump straight to
the one you need otherwise.

| File | Covers |
| --- | --- |
| [01-architecture.md](01-architecture.md) | The three memory tiers, the write path, the read path, and what each module in `nomem/` does |
| [02-retrieval-and-reranking.md](02-retrieval-and-reranking.md) | How search and ranking work, the optional reranker, and how the store/index scales as data grows |
| [03-conflict-resolution.md](03-conflict-resolution.md) | Verbatim storage vs. fact extraction, and the LLM-free contradiction/negation rules across their three rounds |
| [04-benchmarks.md](04-benchmarks.md) | Canonical current headline numbers (LoCoMo, LongMemEval, latency, scale), and how they were measured |
| [05-timeline.md](05-timeline.md) | The chronological narrative: the problem, the "no LLM" design decision, and the project's milestones in order |

## Ground rules for anyone writing from this folder

1. **Use the numbers in [04-benchmarks.md](04-benchmarks.md), not numbers
   recalled from memory or from an older post.** They change at every
   release; this folder is updated alongside the release checklist (see
   `docs/releasing.md`), so it should always reflect the latest release.
2. **Always label Mem0's mode.** Mem0 has two modes: `infer=True` (its
   normal pipeline, one LLM call per write) and `infer=False` (raw turns,
   no LLM). The primary comparison is against `infer=True`; LongMemEval so
   far has only been run against `infer=False` because `infer=True` would
   cost roughly $210 on that dataset. Say which one a number is against.
3. **State confidence intervals and "within noise" results honestly.** Not
   every per-category lead is statistically significant; the per-category
   table in 04-benchmarks.md says which ones are.
4. **Never claim "state of the art".** LoCoMo has known gold-label errors,
   and other vendors' headline numbers (including Mem0's own managed
   platform, which uses a different token budget) are not directly
   comparable to NoMem's self-hosted, 1,000-token numbers.
5. **Don't invent a number, a module name or a behavior.** Every file in
   this folder cites the module or doc it came from; if something isn't
   covered here, check the repository (`docs/decisions.md`, `CHANGELOG.md`,
   the module's own docstrings) before writing it, rather than guessing.

## Links

- Repository: <https://github.com/saswattulo/NoMem>
- Docs site: <https://saswattulo.github.io/NoMem/>
- PyPI: <https://pypi.org/project/nomem-ai/>
- Decision log: `docs/decisions.md`
- Changelog: `CHANGELOG.md`
- What was tried and dropped: `benchmarks/TRAJECTORY.md`
