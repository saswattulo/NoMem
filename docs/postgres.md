# Postgres

SQLite is NoMem's default store and needs nothing else. Use Postgres when
several processes or machines share one memory, or to keep memory in the
database the rest of your app already uses. Nothing changes in how NoMem
works: the same rules index the same text, and no model is called.

```bash
pip install "nomem-ai[postgres]"   # psycopg 3
```

## Using it

Pass a URL wherever a SQLite path goes:

```python
from nomem import NoMem, MemoryService

mem = NoMem(user_id="saswat", db="postgresql://app@db.example.com:5432/app")
svc = MemoryService("postgresql://app@db.example.com:5432/app")
```

```bash
nomem serve --db postgresql://app@db.example.com:5432/app
nomem mcp   --db postgresql://app@db.example.com:5432/app
NOMEM_DB=postgresql://app@db.example.com:5432/app nomem serve
```

Any libpq URL works. Keep the password out of code with `PGPASSWORD` or a
`~/.pgpass` file; if it is in the URL, the startup banner hides it. To share one connection between
several `NoMem` objects, or to choose the schema, make the store yourself:

```python
from nomem import NoMem, PostgresStore

store = PostgresStore("postgresql://app@db.example.com/app", schema="nomem")
work = NoMem(user_id="alice", session_id="work", db=store)
home = NoMem(user_id="alice", session_id="home", db=store)
```

| Argument | Default | Meaning |
|---|---|---|
| `dsn` | | libpq connection string or `postgresql://` URL. |
| `schema` | `"nomem"` | Schema for NoMem's tables, created if missing. Use one per app or tenant to keep stores apart in one database. |
| `vector` | `None` | `None`: use pgvector when the `vector` extension is installed or can be created. `False`: keep vectors as bytes and search them in memory, as with SQLite. `True`: require pgvector. |

The first connection creates the schema, tables and a text-search
dictionary. Its role needs `CREATE` on the database (for the schema), or
create the schema beforehand and grant it. pgvector needs the extension
installed on the server; `CREATE EXTENSION vector` is tried once.

## What is stored where

The tables are the SQLite store's tables (messages, annotations, entities,
times, slots, conflicts, frames, facts, vectors), plus a term table for
keyword search. Everything a user wrote can be deleted with `forget()` and
`erase_user()`, as with SQLite.

**Keyword search** is BM25 with the formula and constants SQLite FTS5 uses
(k1 = 1.2, b = 0.75, the same IDF), computed in SQL. Words are split as FTS5's
`unicode61` tokenizer splits them and stemmed with Postgres's Porter
dictionary under FTS5's `porter` rules. Each message's own words and its
neighbours' words (the turn before and after it, used to find a short reply
through the turn it answers) are indexed separately, as in SQLite. Scores
match SQLite's to about 15 decimal places.

**Vectors** (when you pass an embedder) go in a pgvector column, and the
nearest-neighbour search runs in Postgres: an exact scan of the user's (or
session's) vectors, so results are the same as SQLite's exact search and no
vectors are loaded into your Python process. Without pgvector, vectors are
stored as bytes and searched in memory exactly as with SQLite (including the
approximate index above 200,000 vectors).

## Results

Benchmarks run on Postgres with `python benchmarks/run_all.py --postgres URL`,
which gives each memory the benchmarks build its own fresh schema, as each
gets its own SQLite store by default.

Measured on one 4-CPU cloud machine, Postgres 16 with pgvector on the same
machine (Unix socket), 1,000-token budget, no model in the default rows:

| | SQLite | Postgres |
|---|---|---|
| LoCoMo search R@5 / R@10 / context recall | 61.9 / 71.5 / 77.2 | 62.0 / 71.5 / 77.3 |
| LongMemEval (100 q) turn R@5 / R@10 / context recall | 73.0 / 79.0 / 78.0 | 73.0 / 79.0 / 78.0 |
| LoCoMo `add` / `search` / `build_context` p50 | 0.7 / 4.5 / 7.7 ms | 5.5 / 11.0 / 17.3 ms |
| 100,000 messages: ingest, search p50 | 1,828/s, 10.8 ms | 177/s, 26.6 ms |
| Stress invariants, updated-facts benchmark | 0 violations, 40/40 | 0 violations, 40/40 |

With the Model2Vec embedder (`--embedder model2vec`, vectors in pgvector):

| | SQLite | Postgres |
|---|---|---|
| LoCoMo search R@5 / R@10 / context recall | 64.1 / 74.7 / 80.4 | 64.1 / 74.6 / 80.4 |
| LongMemEval (100 q) turn R@5 / R@10 / context recall | 79.2 / 86.7 / 82.1 | 79.2 / 86.7 / 82.1 |
| LoCoMo `add` / `search` p50 | 1.7 / 5.8 ms | 9.7 / 16.1 ms |
| 100,000 messages: ingest, search p50 | 691/s, 29.6 ms | 119/s, 65.7 ms |

Retrieval quality is the same as SQLite. The 0.1-point LoCoMo differences
come from scores that differ only in the 15th decimal place (floating-point
sums taken in another order), which can swap two hits. Postgres is
slower per call because every store operation is a round trip to the server
(about 30 on each `add()`, and a commit), which matters most for bulk
imports; over a network, add the round-trip time to each of those.

## Erasure

`erase_user()` deletes every row of the user and then runs `VACUUM FULL` on
NoMem's tables (`scrub()`), so the deleted text is not left in their files.
`VACUUM FULL` locks each table while it rewrites it. Copies outside those
tables, such as the write-ahead log until it is recycled, replicas and
backups, are the database operator's to manage, as for any other data in
Postgres.

## Limits

- Vector search is an exact scan per user. That is fast up to tens of
  thousands of vectors per user; NoMem does not create an approximate
  (HNSW/IVFFlat) index.
- Concurrent writers are safe, but they serialize briefly on the keyword
  index's two statistics rows (document count and total length).
- `scrub()` takes exclusive locks while it runs; schedule it like other
  maintenance on a busy database.
