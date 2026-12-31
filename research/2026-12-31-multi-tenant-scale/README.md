---
date: 2026-12-31
agent: ChatGPT (NoMem weekly research review / local benchmark conversation)
area: scaling
status: tried
related:
  - docs/scaling.md
  - benchmarks/scale_bench.py
  - research/2026-12-05-llm-free-robustness-findings.md
  - PR #98
summary: Native v0.10.0 SQLite pilot across 1,000 tenants and 199,900 messages; shared-topic retrieval slows substantially with corpus size and concurrency, while sampled exact retrieval and isolation checks pass. The 100M target is untested.
---

# Multi-tenant SQLite scaling pilot

## Motivation and scope

The requested target was **1,000 users × 100,000 messages each = 100,000,000
messages** in one shared store. The local execution environment had
approximately 19 GB of free disk, 9.7 GiB total RAM and 9 vCPUs. A full run
would not fit, so the pilot separates tenant cardinality from individual
history depth. The full-run storage preflight also refused the requested
allocation; no 100M-message database was built.

This extends, rather than repeats, [the existing single-user scale benchmark](../../docs/scaling.md).
That benchmark uses long real LongMemEval histories and Model2Vec; its
latencies and recall are not directly comparable with this synthetic,
rules-only test. The same scaling documentation already identifies the
whole-store filtered FTS fallback for many users. This pilot measures the
impact of shared terms and multiple tenants on the released implementation.
No production changes or LLM/API calls were made.

- Source: NoMem 0.10.0, commit
  [e084817b0b43c5903451e8b5cf1ad8fd97deef57](https://github.com/saswattulo/NoMem/commit/e084817b0b43c5903451e8b5cf1ad8fd97deef57).
  The fetched package files were checked against their Git blob hashes.
- Python 3.12.16; SQLite 3.55.0, FTS5 enabled; one disk-backed SQLite file,
  WAL, native `NoMem.add()`, one committed transaction per message.
- Synthetic English records averaging 113.42 characters, with a tenant
  marker and exact per-tenant record key. Repeated natural-language topic
  phrases deliberately occur across many tenants. No historical user data.
- Rules-only (`embedder=None`), annotation and conflict detection enabled,
  guard enabled, `strict_budget=True`, 1,000 `ApproxCounter` tokens,
  `scope="user"`; sessions of 100 messages, session identifiers shared
  across tenant namespaces. Fixed random seed 20261231 for query cohorts.
- No production process-level or host-level memory totals were measured;
  RSS is the benchmark process's Linux VmHWM/VmRSS, excluding filesystem
  page cache and separate processes. Database size includes checkpointed
  on-disk indexes but not additional disk headroom.
- The first 10,000-message checkpoint used SQLite `synchronous=FULL` (2).
  Loading was interrupted at 15,889 committed messages and resumed using
  `synchronous=NORMAL` (1) for the rest of the pilot. **Write timings from
  these two modes are not a like-for-like speed comparison.** Each later
  stage measures only its sampled/resumed native adds. Read tests were
  serial unless explicitly marked concurrent.

## Actual stored data and write performance

| Stage | Tenants | Messages | Messages per tenant | DB size (MB, decimal) | Process peak RSS (MiB) | Native adds/s | Add p50/p95/p99 (ms) | Durability |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- | --- |
| Balanced 10 | 1,000 | 10,000 | 10 | 9.82 | 34.27 | 227.18 | 3.29 / 9.89 / 20.99 | FULL |
| Balanced 100 | 1,000 | 100,000 | 100 | 101.74 | 38.04 | 633.29 | 0.93 / 4.10 / 11.28 | NORMAL |
| Deep 10K | 1,000 | 109,900 | 10,000 + 999 × 100 | 110.58 | 38.04 | 543.84 | 1.02 / 4.87 / 14.29 | NORMAL |
| Deep 100K | 1,000 | 199,900 | 100,000 + 999 × 100 | 203.53 | 40.20 | 610.86 | 0.95 / 4.23 / 11.53 | NORMAL |

Adds/s is calculated from the sum of measured native add durations, not
end-to-end wall time or a multi-writer service throughput. The corresponding
add sample sizes are 10,000, 84,111 (resumed portion of balanced 100),
9,900 and 90,000. The final database contains 203,526,144 bytes and
1,018.14 bytes/message. All four stages passed SQLite `quick_check` and
verified actual row and distinct-user counts. The final distribution is
skewed; it is **not** 100,000 messages for every tenant.

## User-wide read performance

Each stage samples 60 tenants for a shared exact record key and 40 for
broad common-topic search. The balanced-100 stage additionally checks the
other 940 tenants for exact-record retrieval. A common-topic target is
arbitrary and is not meaningful evidence recall.

| Stage | Exact search p50/p95 (ms) | Exact context p50/p95 (ms) | Broad search p50/p95 (ms) | Broad context p50/p95 (ms) |
| --- | --- | --- | --- | --- |
| 10K | 6.21 / 12.96 | 6.26 / 12.97 | 7.48 / 17.72 | 8.41 / 16.83 |
| 100K | 7.81 / 11.61 | 8.78 / 15.17 | 70.89 / 146.01 | 81.55 / 191.96 |
| 109.9K | 8.06 / 11.20 | 8.31 / 12.66 | 75.14 / 127.77 | 90.50 / 139.68 |
| 199.9K | 9.36 / 15.90 | 10.48 / 19.07 | 118.72 / 262.01 | 146.45 / 287.63 |

The 100K-stage exact results above are for the 60-query cohort; the 940
remaining tenant probes independently had p50/p95 search 8.21/17.40 ms
and context 8.65/19.76 ms. All **1,000/1,000** exact-record targets
were found in both top-10 search and the packed context.

At the balanced stages, broad-topic median search grows 9.47× for a
10× increase in total messages; exact median search grows only 1.26×.
This is workload-specific observed degradation, not a causal isolation
of corpus size alone: tenant history depth, corpus composition, database
layout/cache state and execution time also change between stages.

### Heavy tenant: exact records versus common topics

| User history | Query class | n | Search p50/p95 (ms) | Context p50/p95 (ms) |
| --- | --- | ---: | --- | --- |
| 10,000 | Exact record | 20 | 0.624 / 3.524 | 0.850 / 3.719 |
| 10,000 | Broad topic | 12 | 67.352 / 128.693 | 91.605 / 154.429 |
| 100,000 | Exact record | 20 | 0.488 / 1.128 | 0.750 / 1.861 |
| 100,000 | Broad topic | 12 | 158.345 / 334.878 | 216.623 / 329.987 |

The heavy tenant's exact keys are mostly rare in the shared store; they
must not be treated as a representative average retrieval latency.
All 20 exact records at both depths were retrieved and packed.

Across all stages, the pilot executed 1,404 paired search/context probes
(2,808 calls). There were zero observed marker-based cross-tenant leakage
operations and zero context-budget overruns. This is a finite synthetic
smoke test, not proof of tenant security, correctness on arbitrary queries,
factual accuracy, QA accuracy or production reliability. No LoCoMo or
LongMemEval QA score is implied.

## Small concurrent-read profile (final shared database)

The supplementary test uses 32 requests per arm, separate SQLite
connections per worker, 1 or 8 worker threads, light tenants, and native
`build_context()`. Connection creation is outside the timing interval.

| Query | Workers | Context p50/p95 (ms) | Throughput (req/s) |
| --- | ---: | --- | ---: |
| Exact | 1 | 8.87 / 13.57 | 102.26 |
| Exact | 8 | 52.87 / 95.08 | 128.30 |
| Broad | 1 | 156.03 / 290.08 | 5.70 |
| Broad | 8 | 731.70 / 1,488.52 | 8.01 |

Zero marker isolation violations or budget overruns across the 128
concurrent-profile context builds. Broad throughput improved modestly
while p95 latency deteriorated substantially. This is a short read-only
profile, not sustained traffic, concurrent writes, 1,000 simultaneous
connections, or a production SLO. Timing quantiles are empirical and
particularly noisy at n=4/12/20/32; no repeated-run confidence intervals.

### Component timings and source-based hypothesis

In a separate profile (4 broad queries for the heavy tenant, 12 for light
tenants), the heavy tenant's median user-scope keyword and neighbour
ranker times are 75.527 ms and 74.227 ms, respectively. Corresponding
session-scope medians are 5.431 and 7.193 ms. User-scope full-search
median is 139.395 ms versus 11.256 ms at session scope. These are
independent timings, not additive, and different scopes have different
coverage and semantics.

The v0.10.0 implementation of
[`SQLiteStore.fts_scored`](https://github.com/saswattulo/NoMem/blob/e084817b0b43c5903451e8b5cf1ad8fd97deef57/nomem/store.py)
first attempts global BM25 ranking plus user selection for user scope
(`_fts_user_first`); if too few matching candidates belong to the user it
falls back to the filtered FTS query. `near_scored` also filters matches
on the user ID; session queries can narrow the row ID range instead.
Common terms across a shared file can therefore require work over many
other users' index postings. The measurements support the previously
documented shared-index bottleneck; they do not isolate how much slowdown
comes from the fallback versus ranking, filtering, cache and I/O, or
thread scheduling. No changed ranking algorithm was tested.

## Target feasibility (estimated only; not a tested limit)

At 1,018.14 bytes/message, 100M of these short synthetic rules-only messages
would require about **101.8 GB** decimal before WAL, temporary data, backups
or maintenance space; recommend at least 150 GB free SSD for this workload
and a measured preflight. Real long conversations and embeddings could
require much more (the historical real-text Model2Vec single-user test
used 595 MB for 100K turns, under a different workload).
Based simply on the observed native-add rates, 100M would take ~122 hours
at 227.18 adds/s (FULL), or ~44–46 hours at 610.86–633.29 adds/s (NORMAL).
These arithmetic projections exclude further rate degradation, iteration
overhead, integrity checks, query phases, and maintenance; they are not
guaranteed times or resource measurements at 100M scale.

## Next research (proposed; not shipped)

1. Tenant-aware FTS candidate selection: prototype an indexed tenant
   constraint intersected with content terms for **both** keyword and
   neighbour indexes. Verify top-k equivalence within existing user/session
   scopes, BM25 weighting/corpus statistics, and no cross-tenant results;
   preserve native ranking behavior unless differences are explicitly
   measured. Benchmark common and rare terms, varying tenant count at
   fixed messages/tenant and varying depth at fixed tenant count.
2. Compare shared SQLite against per-tenant or hash-sharded SQLite and the
   existing PostgreSQL backend, using identical generated data and
   durability/isolation requirements. Include interleaved writes, cold and
   warm readers, p50/p95/p99, QPS, error rates, process and aggregate
   memory, disk cost, recovery and migration overhead. Sharding changes
   ranking corpus statistics; assess recall and ranking alongside speed.
3. On adequate storage, stage a **balanced** full run from 10 to 100 to
   1K to 10K to 100K messages per tenant. Keep the same native API and
   query fixtures. Repeat with realistic text and optional embeddings
   separately. Freeze query seeds, test held-out fixtures, report failure
   counts and empirical latency distributions. Avoid extrapolating p95
   linearly from this pilot.

## Reproduction and artifacts

Use a checkout or package pinned to v0.10.0. The scripts make no model
API calls. Run from the repository root:

```sh
# Use a fresh DB and output path.
DIR=research/2026-12-31-multi-tenant-scale
PYTHONPATH=. python "$DIR/nomem_multitenant_benchmark.py" \
    --users 1000 --balanced 100 --deep 100000 \
    --db pilot.db --out pilot.json --sync FULL

# Optional supplementary profile after the pilot completes.
PYTHONPATH=. python "$DIR/profile_reads.py" --db pilot.db --out profile.json

# 100M target: only on adequately provisioned storage, not run here.
PYTHONPATH=. python "$DIR/nomem_multitenant_benchmark.py" \
    --users 1000 --balanced 100000 --deep 100000 \
    --db full.db --out full.json --sync FULL
```

The extended harness adds bounded latency sampling, additional balanced
stages and a conservative disk-capacity preflight. It was smoke-tested
with 3 users and 44 messages; use `--resume` with identical workload
arguments after the first checkpoint. Durability selection is explicit.
The as-run pilot script initially used FULL, then resumed loading with
`--resume --sync NORMAL`; it is frozen as a record of the experiment.
A fresh FULL-only run is a useful controlled repeat but will not reproduce
the mixed-durability write timings exactly.

- [as_run_pilot.py](as_run_pilot.py): measured pilot code.
- [nomem_multitenant_benchmark.py](nomem_multitenant_benchmark.py): extended harness for future larger runs.
- [profile_reads.py](profile_reads.py): supplementary component and concurrent-read test (assumes the pilot's generated tenant and topic fixtures).
- [pilot_results.json](pilot_results.json), [read_profile_results.json](read_profile_results.json): raw measured summaries.
- [pilot_log.txt](pilot_log.txt): original execution log.

No generated database, private conversations, credentials, or raw user
data is included or needed. No runtime behavior or canonical benchmark
claims are changed by this research note.
