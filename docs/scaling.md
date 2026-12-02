# Scaling to large stores

NoMem keeps everything in one SQLite file and adds no service, so the
question is how it holds up when one user has a lot of history. This page
measures one user with **100,000 real messages**, says where the time goes,
and explains the vector index that takes over above 200,000 vectors. No LLM
is involved anywhere.

## The 100k benchmark

`benchmarks/scale_bench.py` builds a single-user store from the first
100,000 unique turns of LongMemEval's haystack sessions (real chat text,
9,636 sessions, real dates, Model2Vec `potion-base-8M` vectors), then asks
200 LongMemEval questions with `scope="user"`, so each question's evidence
sits among ~100k turns from other conversations. Each query phase runs in a
fresh process. 4 CPUs, 2026-12-01.

| At 100,000 messages | Before the scaling work (main, 2026-12-01) | 0.4.0 |
| --- | --- | --- |
| `search(k=10)` p50 / p95 | 93 / 202 ms | **34 / 59 ms** |
| `build_context` p50 / p95 | 215 / 342 ms | **55 / 78 ms** |
| First query after opening (load vectors) | 3.2 s | **0.6 s** |
| Peak RSS of a reading process | 1,310 MB | **252 MB** |
| Writes per second, 90k -> 100k | 59* | **135** |
| Writes per second, whole build | 79* | **132** |
| Retrieval results | | identical |

\* Write rates in the first column were measured on the 0.4.0 branch before the
write-path fix (the build was not repeated on main); main's write path is
the same apart from vector bookkeeping, which is cheaper here.

"Identical" is checked two ways: the LoCoMo and LongMemEval retrieval
benchmarks (`run_all.py --embedder model2vec`) give the same recall to the
decimal on both versions, and the 100k run finds the evidence turn for the
same share of questions (46.5% in the top 10, 44.0% in a 1,000-token
context; low because every other conversation's turns are distractors).

Disk: 595 MB, about 6 KB per message (these turns average 990 characters).
Vectors (137 MB), the messages (135 MB) and the FTS index's own copy of the
text (134 MB) are the largest parts.

## Where the time went

Profiling the 100k store showed that the vector search was never the
problem: an exact numpy scan of 100,000 256-dimensional vectors takes about
2-3 ms. The time went to SQLite work that grew with the store:

- **User-wide keyword search** filtered the FTS table on its `user_id`
  column, which makes SQLite read every matching row's stored record. It now
  takes the store-wide BM25 top 4k and keeps this user's rows with
  primary-key lookups. The store-wide order restricted to one user is that
  user's order, so the result is the same; when the user has too small a
  share of a shared store to fill k, it falls back to the filtered query.
- **Session keyword search** (also used on every write that carries an
  update cue, to find the statement being updated) matched the whole store
  and filtered afterwards, so writes slowed from 120 to 59 msg/s as the
  store grew. In stores created by 0.4.0 or later an FTS row's rowid is its
  message id, so a session's search seeks to that session's id range.
  Stores written by earlier versions keep the old path and stay correct.
- **Entity and session lookups** walked the user's whole index instead of
  seeking: fixed with query hints, same results.
- **Conflict markers** were looked up once per candidate per budget check
  (about 185 queries per `build_context`); now once per query.
- **Vectors** were held as Python lists of floats (about 30 bytes per
  number) and copied again into a matrix. They are now streamed from SQLite
  into one pre-sized float32 matrix: 4 bytes per number, 103 MB for 100k.

## The vector index

`nomem.ann.VectorIndex` holds one scope's vectors (a session, or every
session of a user). Below `IndexConfig.threshold` (200,000 vectors) it scans
them all, which is exact and takes a few milliseconds. Above it, it builds an
inverted-file (IVF) index in pure numpy: k-means clusters (`sqrt(n)` of
them), and each query scores only the vectors in the closest `nlist // 8`
clusters. New messages are searchable at once (they sit in a small tail that
every query scans); the clusters are re-assigned when the tail reaches 10% of
the index and retrained when the index has doubled.

Recall of the IVF top-k against an exact scan of the same vectors
(LongMemEval text, potion-base-8M, 300 questions):

| Vectors | Exact scan | IVF, default `nprobe` | IVF recall@10 | IVF recall@100 | Build |
| --- | --- | --- | --- | --- | --- |
| 100,000 | 1.6 ms | 1.0 ms | 0.971 | 0.959 | 3 s |
| 199,509 | 3.5 ms | 1.7 ms | 0.979 | 0.970 | 5 s |
| ~1,000,000 (synthetic*) | 26 ms | 10.7 ms | 0.989 | 0.987 | 14 s |

\* LongMemEval has ~200k unique turns; the 1M row stacks them with four
noisy copies, which clusters more easily than real text, so treat its recall
as optimistic.

Two honest notes. First, Model2Vec's static embeddings cluster loosely, so
IVF needs to scan about 1/8 of the vectors to keep recall near 0.97; the
speed-up is 2x at 200k and 2.5x at 1M, not 100x. Second, at 100k the vector
ranker is one ranker of five and its 2-3% recall loss did not change the end
result much (evidence in top 10: 46.5% exact, 45.5% IVF), but there is no
reason to pay it, which is why IVF starts at 200,000.

```python
from nomem import IndexConfig, NoMem
from nomem.embed import Model2VecEmbedder

# defaults: exact below 200k vectors, IVF above
emb = Model2VecEmbedder(index=IndexConfig(threshold=100_000, nprobe=64))
mem = NoMem(embedder=emb, scope="user")

# always exact, or IVF as soon as there is anything to cluster
Model2VecEmbedder(index=IndexConfig(mode="exact"))
Model2VecEmbedder(index=IndexConfig(mode="ivf"))
```

`embedder.similar(store, user_id, session_id, text, k, exact=True)` forces a
full scan for one call, which is how the benchmark measures recall.

## Limits and what comes next

- The index lives in memory and is rebuilt when a process first searches a
  scope (0.6 s to load 100k vectors; IVF adds ~3-4 s of k-means above the
  threshold). It is not persisted.
- Building the IVF index sorts the matrix in place, which briefly needs a
  second copy of it.
- Writes are dominated by the annotation and conflict rules on long turns
  (about 7 ms per 1,000-character turn), not by storage.
- The FTS index stores its own copy of every message. An external-content
  FTS table would save about a fifth of the file; it needs a migration, so
  it is left for the Postgres backend work.
- For many users in one file, user-wide keyword search falls back to the
  filtered query, whose cost grows with the whole store. A server backend
  (Postgres) is the planned answer.

Run it yourself (data download in `benchmarks/README.md`; the first build
takes ~13 minutes, later runs reuse the store):

```bash
python benchmarks/scale_bench.py --n 100000 --json benchmarks/scale_results.json
```
