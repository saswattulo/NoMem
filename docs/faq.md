# FAQ

**Does NoMem call an LLM anywhere?**
No. Not on write, not on read, not for compaction. Facts, dates, entities,
importance and contradictions come from deterministic rules. The only
optional model is a small embedding model for the vector ranker, and the core
works without it.

**Then who reasons about the memories?**
Your agent's own model, at answer time. NoMem's job is to put the right
evidence in front of it, verbatim and dated, within a budget. Deciding what a
memory means is left to the model that is already reading the prompt.

**Is it slower or worse than an LLM-based memory?**
Writes are much faster (about 3 ms on disk, versus one or more model calls
per message) and free. For retrieval quality, see
[Benchmarks](benchmarks.md) and [NoMem vs Mem0](comparison.md). What NoMem
cannot do is answer a question that needs a fact the user never stated in a
retrievable way; an LLM extractor sometimes infers those, and sometimes
invents them.

**What happens when facts change?**
Both versions are kept. The newer one is linked to the older one as a
conflict, and retrieved memories show a `[CONFLICT: ...]` marker with both
dates. The Known-facts card shows the current value and what it replaced.
See [Facts and contradictions](facts-and-conflicts.md).

**Is the token budget exact?**
It is exact for whatever counter you use. With `tiktoken` installed
(`nomem-ai[openai]`), counts are exact for OpenAI tokenizers and close for
others. Without it (or offline, when tiktoken can't download its encoding),
NoMem uses `ScriptCounter`, an estimate that knows CJK, Indic and other
scripts and leans about 10-20% high, so the budget is "under that counter".
Pass an exact counter when a limit must hold for one model.

**Does it work for languages other than English?**
Storage, keyword search, duplicate detection, the budget and the log work in
any language. Text is indexed after Unicode normalisation (NFKC, case
folding, zero-width characters removed), words keep their combining marks
(Hindi, Arabic, Thai), and Chinese, Japanese and Thai are searched by
character pairs, so "東京" finds "東京に住んでいます" (see
[Text normalisation](retrieval.md#text-normalisation)). Names with accents
("José", "Málaga") are found as entities. The rule-based annotators (facts,
dates, update cues) are English-only today; pluggable pattern packs are on
the roadmap.

**How big can it get?**
One user with 100,000 real chat messages: `search` takes 34 ms and
`build_context` 55 ms at p50, a reading process peaks at 252 MB, and the file
is about 6 KB per message (see [Scaling](scaling.md)). Vector search switches
to an approximate index above 200,000 vectors. It is one SQLite file, so the
usual SQLite limits apply.

**How do I delete everything about one user?**
`mem.erase_user()` (or `MemoryService.erase_user(user_id)`, `DELETE
/v1/users/{user_id}` on the HTTP API, or the MCP tool `erase_all_memories`
with `nomem mcp --allow-erase`) deletes the
user's messages in every session, their pinned and extracted facts, and
every index built from them; other users are untouched. It then scrubs the
file: SQLite's `secure_delete` zeroes freed space, the keyword index is
rebuilt so it keeps no terms from deleted rows, the file is rewritten with
`VACUUM`, and a WAL log is truncated. Afterwards none of the user's text can
be read back from the database file (`tests/test_erase.py` checks the raw
bytes). The scrub rewrites the whole file: 0.35 s for a 44 MB store with 50
users. `forget(ids)` zeroes the deleted text too; pass `scrub=True` to also
clear its keyword-index terms. The servers scrub by default: `DELETE
/v1/messages/{id}`, `MemoryService.forget()` and the MCP tool `forget_memory`
(with `--allow-forget`) leave none of the deleted text in the file. Copies outside the file (backups, a deleted
rollback journal still on disk, your own logs) are up to you. Because NoMem
calls no LLM, stored text is never sent to a model provider in the first
place.

**Can several processes share the database?**
SQLite allows one writer at a time. For many clients, run one
`nomem serve` and talk to it over HTTP.

**Why is it called `nomem-ai` on PyPI?**
The name `nomem` was already taken by an unrelated project. The import name
(`import nomem`) and the command (`nomem`) are unchanged.

**What license?**
Apache-2.0.
