# Final native render cache qualification

**Hold merge, including opt-in promotion.** The default-off PostgreSQL 16-worker mixed median exceeded the 10% regression ceiling. Every other cell passed its median-of-trials gates. Enabled performance passed in every cell. Leave the default disabled. No QA, evidence scoring, remote inference or API spending.

[Pre-execution protocol](FINAL_PROTOCOL.md) · [Trial metrics, gates and 30-second samples](final_results.json)

## Mixed operations

54 isolated processes, 21,600 measured operations, including 12,960 context builds. Medians of three rotated trial statistics, times in ms. R = release, D = disabled, E = enabled. Tail percentiles use nearest rank. Throughput includes checks, submission and pool startup. Individual latencies include service contention from worker start through return, excluding executor queue and validation. RSS covers client process lifetime through the timed batch including model loading.

| Backend / threads | Mixed p50 R/D/E | Mixed p95 R/D/E | Mixed p99 R/D/E | Context p50 R/D/E | Operations/s R/D/E | Peak KiB R/D/E |
|---|---|---|---|---|---|---|
| sqlite-1 | 26.52/24.05/18.91 | 180.50/174.40/88.06 | 232.44/269.00/115.39 | 85.33/82.74/41.24 | 14.79/14.66/28.28 | 223476/223784/223808 |
| sqlite-4 | 214.68/196.23/128.63 | 557.68/568.40/347.34 | 989.99/761.72/443.83 | 234.78/227.30/140.64 | 14.57/15.41/27.07 | 227460/227944/227404 |
| sqlite-16 | 987.21/1018.31/548.48 | 3377.79/2141.31/1467.09 | 4639.46/3134.19/2422.48 | 1000.57/1090.42/582.50 | 15.53/16.85/28.17 | 234668/235768/235028 |
| pg-1 | 41.13/42.55/27.57 | 203.80/204.92/101.25 | 278.36/277.37/132.36 | 104.68/95.31/47.83 | 11.77/11.37/22.69 | 226504/226504/226672 |
| pg-4 | 295.56/309.92/161.43 | 715.85/715.48/377.61 | 1024.05/948.90/574.66 | 332.23/336.47/174.34 | 12.40/12.17/21.31 | 228384/228724/228720 |
| pg-16 | 1027.75/1315.81/674.88 | 2753.33/2853.72/1649.23 | 3976.48/3689.18/2378.96 | 1053.97/1300.21/677.99 | 14.26/14.00/23.80 | 232796/233388/233268 |

### Ratios against frozen gates

| Cell | D/R p50 ≤1.10 | D/R p95 ≤1.10 | Context D/E ≥1.25 | E/D p95 ≤1.05 | E/D p99 ≤1.05 | E/D throughput ≥1 | E/D RSS ≤1.20 | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| sqlite-1 | 0.907 | 0.966 | 2.006 | 0.505 | 0.429 | 1.929 | 1.000 | Pass |
| sqlite-4 | 0.914 | 1.019 | 1.616 | 0.611 | 0.583 | 1.757 | 0.998 | Pass |
| sqlite-16 | 1.031 | 0.634 | 1.872 | 0.685 | 0.773 | 1.672 | 0.997 | Pass |
| pg-1 | 1.034 | 1.005 | 1.993 | 0.494 | 0.477 | 1.995 | 1.001 | Pass |
| pg-4 | 1.049 | 0.999 | 1.930 | 0.528 | 0.606 | 1.751 | 1.000 | Pass |
| pg-16 | 1.280 | 1.036 | 1.918 | 0.578 | 0.645 | 1.700 | 0.999 | **Fail** |

### PostgreSQL at 16 workers

| Rotation | Release mixed p50 | Disabled mixed p50 | Release acquisition p50 | Disabled acquisition p50 |
|---|---:|---:|---:|---:|
| R D E | 1027.7 | 1315.8 | 936.3 | 1236.7 |
| E R D | 1098.5 | 1341.9 | 1016.4 | 1200.4 |
| D E R | 993.5 | 1162.5 | 888.6 | 1062.8 |

The immediate bottleneck was service lock contention. Median acquisition time across rounds increased from 936 to 1,200 ms alongside the 288 ms mixed latency gap. Context p50 after subtracting acquisition time per operation rose from 127.9 to 145.1 ms. With half the traffic targeting a single session, longer critical sections can delay many queued operations. These medians are descriptive and do not add linearly. The disabled path allocates no render memo. The measurements cannot distinguish an underlying code cost from scheduling, database or host effects. The root cause of the longer waits remains unresolved. All three rotations breached the gate, so the result stands. No follow-up experiments were run.

The three rounds show substantial timing variation. For example, pg-4 enabled mixed p50 ranged from 146 to 275 ms. See each trial in JSON for action-specific tails and acquisition times. Four observations above p99 per 400-operation trial make tails sensitive to scheduling. These measurements cover one local service and one store with a two-CPU quota.

## Correctness and isolation

- Seed 108. Six sessions across three users with 64/16/24/32/40/48 messages, four payload sizes and 1K/2K/4K budgets. Per trial, 240 context builds, 80 inserts, 40 replacements, 20 searches and 20 deletions. Distinct original targets. Replacement uses forget and add under the service user lock. No service edit method exists. This models successful single-service mutations without crash atomicity. Secure file scrubbing is disabled.
- The 18 initial full response probes matched by combined digest across all nine runs per cell. After writes, 648 additional candidate pairs matched exactly with the flag toggled on the same snapshot. No requirement for identical concurrent completion order or generated IDs. All final session inventories matched the expected marker sets. Checks rejected foreign session markers and old markers already retired when each read started. A further 60 targeted searches per trial checked retired markers. These are observed sentinel checks, not proof against every leakage mode.
- Zero detected scope, stale read, token recount, budget, busy or cleanup failures. Explicit LRU, oversized bypass and forced renderer failure tests passed. The failure test verifies the session reference is reset and even an externally captured memo holds no entries or accounted bytes. Sustained success checks also required zero live memo weak references after every build.

## Sustained memory

Two simultaneous candidate processes each completed 1,800 matched builds over 30 minutes, alternating SQLite and PostgreSQL at one request per second. All complete response digests matched across the streams. Same fixed corpus per backend with two sessions of 72 messages. No extension trigger fired. RSS sampled every 30 seconds. Compare minutes 5–10 with 25–30 using medians of interval statistics. Each backend contributes 15 requests per interval, so its interval p95 is the maximum.

| Mode | RSS KiB early → late | Peak KiB (getrusage) | SQLite p50 / p95 ms early → late | PostgreSQL p50 / p95 ms early → late |
|---|---|---:|---|---|
| Disabled | 216914 → 208028 | 226588 | 143.55 / 192.74 → 138.28 / 191.31 | 156.05 / 227.02 → 151.68 / 198.58 |
| Enabled | 216780 → 208064 | 226208 | 74.96 / 111.05 → 73.58 / 104.77 | 83.22 / 116.99 → 81.94 / 124.63 |

Enabled PostgreSQL interval p95 rose 6.5% while p50 declined. The 5% tail gate applies to mixed operations above. No persistent RSS growth appeared. Peak ratio 0.998. Linux statm and resource counters can differ slightly. RSS covers both backends in each client, excludes PostgreSQL server processes and cannot attribute pages to individual components.

The enabled probe counted 5,130,600 hits and 65,400 misses (98.74% hit rate), zero evictions, at most 40 entries and 64,792 accounted bytes, and 1,800 clears. Disabled recorded no memo activity. The workload stayed below capacity, so eviction behavior is covered separately by the bounds test. Instrumentation adds overhead only to the sustained cache measurements. Both clients held two embedding matrix scopes throughout and the database corpus was fixed. Python allocated block medians rose by about 582 disabled and 738 enabled, including accumulating telemetry. Block counts do not measure bytes. The shared RSS decline and empty weak sets provide no evidence of retained render data. No allocator, database buffer or embedding heap attribution is inferred. Fixed reads cannot establish long-term write-heavy memory behavior.

## Reproduction

Linux x86-64, EPYC 7763, two CPU quota, 8 GiB limit. Python 3.12.14, tiktoken 0.14.0, model2vec 0.13.0, model2vec-rs 0.6.1, NumPy 2.5.5, psycopg binary 3.3.11, PostgreSQL 16.2 with pgvector 0.6.2. Use the PR #102 offline environment with psycopg available (or set EXTRA_SITE to its site-packages directory). All 71 private manifest checks passed. The runner validates local Potion and o200k_base hashes. No private text is used. Start a disposable local PostgreSQL instance with vector installed in public and permission to create temporary schemas. Use a fresh output directory. Run from the PR root with the published harness and unchanged fd46a2a runtime.

```bash
set -e
export BASE=/workspace/r108-base
# If absent, create with git worktree add --detach "$BASE" e084817
export POTION=/workspace/pr102-private/potion
export TIKTOKEN_CACHE_DIR=/workspace/pr102-private/data-gym-cache
(cd /workspace/pr102-private && sha256sum --quiet -c SHA256SUMS)
export F=$(mktemp -d)
export NOMEM_TEST_POSTGRES="${NOMEM_TEST_POSTGRES:?set private test DSN}"
R=research/2027-01-01-native-render-cache
bash "$R/qualify.sh"
(cd "$R" && python aggregate.py)
```

The script runs sustained then mixed sequentially. Both phases can also run separately with sustain and mixed arguments. Mixed resumes completed arm files in that private directory. The published wrapper combines the two launch steps used here. Keep intermediate files private. Only the aggregate JSON and report belong in version control alongside the scripts.
