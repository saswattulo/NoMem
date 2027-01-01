# Native opt-in rendered-line cache · qualification

**[Final qualification](FINAL.md) — hold merge. PostgreSQL at 16 workers failed the default-off median latency gate. No default changes.** Follow-up to #104, which measured 8.49x p50 in an exclusive-owner research wrapper, and #107, which measured exact-counter finance context construction in seconds. Base NoMem v0.10.0 e084817b0b43c5903451e8b5cf1ad8fd97deef57.

The new native NoMem constructor keyword cache_rendered_lines defaults to False and is passed through MemoryService's existing NoMem kwargs. No CLI/API default is changed. It memoizes only the complete rendered archival line, not tokens, retrieved hits, chunks or ranking. The normal line renderer, exact whole-block counting, retrieval, budgeting and logs remain unchanged. The memo is scoped by the existing store lock to a single synchronous build, reset on success/failure, and cleared even if referenced by an exception. No counter method is modified; no per-user or cross-build cache. Key includes user/session, message ID, role/content/date/session, guard/date flags and actual temporal rendering selection, conflict note and update label. Cost-based packing estimates and final blocks use the same memoized renderer when enabled. Default-off selects the original renderer without an additional call per line. One MiB accounted bytes and 1,024 entries; LRU and oversized bypass. Byte accounting conservatively includes references (including shared strings) and mapping overhead allowance; actual Python heap and RSS are not hard-bounded to exactly that number. Global timezone/settings must remain stable during synchronous builds, as with native rendering. Does not address baseline reentrant build semantics, arbitrary runtime monkeypatches or custom renderer overrides with non-pure side effects.

## Original local evidence before exact qualification

SQLite and rules-only retrieval, deterministic generated mixed conversational/document messages, six users, two sessions each, 264 source messages; service session cache capped at four to exercise eviction. Four concurrent threads, fixed requests with user/session scope and 1K/2K/4K budgets. Three isolated-process trials per arm, rotated arm order; 96 requests per trial for ApproxCounter, 48 for ScriptCounter. Warm-up excluded; p50/p95 reported as median of the three trial metrics; per-request time includes service lock waiting after worker start, throughput covers complete request batch including checks/digests. Each response's exact serialized text/messages/tokens/usage/explain/log digest and token count were compared against its paired baseline. Also independently recounted tokens and tested foreign-tenant sentinels. All 1,152 timed requests completed: 720 paired exact response comparisons, no counted budget or observed scope violations, no busy errors, $0 API usage. These are tiny synthetic read loads on local SQLite, not production SLAs or model QA.

| Counter / arm | p50 ms | p95 ms | Throughput req/s | Median process peak RSS KiB |
|---|---:|---:|---:|---:|
| Approx, original release | 71.88 | 183.11 | 48.11 | 33,108 |
| Approx, proposed flag off | 71.05 | 176.29 | 50.10 | 32,976 |
| Approx, proposed flag on | 24.93 | 53.91 | 145.84 | 32,980 |
| Script, proposed flag off | 201.82 | 450.19 | 16.88 | 32,848 |
| Script, proposed flag on | 154.76 | 366.08 | 22.99 | 32,724 |

Relative to patched flag-off, Approx p50 improved 2.85x and throughput 2.91x; Script p50 improved 1.30x and throughput 1.36x. Relative to original release, Approx p50 improved 2.88x, throughput 3.03x. No sampled default-off regression in these final repeated runs. An initial small single-trial prototype was noisier; it used an additional disabled-path per-line function call, removed before the final repeated trials. Peak RSS is whole-process high-water mark at this small scale, not memo heap or sustained memory; indistinguishable at this resolution. See local_summary.json for trial-level aggregate metrics. Test suite: 9 local targeted tests passed, one exact-tokenizer test skipped because pinned tokenizer is in separate private workspace. Tests include 48 configuration parity pairs across Approx/Script, output/log and strict count parity, conflict/date/guard/update/summary/scope variations, memory bounds/oversized bypass, key differences, explicit exceptions and cleanup, erase/forget, concurrent same-instance reads, service read/eviction parity, and concurrent per-tenant write/read/forget lifecycle. No full base test suite, real-model query parity, Postgres, production workload or exact-tokenizer performance verified locally.

## Exact qualification results

Tested candidate `0ed629f` against unmodified `e084817`. [Aggregate trials and gate calculations](exact_summary.json) use the frozen thresholds below. Raw trials and document records remain private. All 71 PR #102 manifest checks passed. The document runner also verified both mapping files, five Potion files and the local o200k_base cache. No answer generation, evidence scoring or paid calls ($0).

### Exact SQLite service

Four workers, 96 measured requests per process after four warm-ups, three rotated rounds. Each column is the median of three trial metrics. The base runs use the release checkout with the flag omitted, recorded as `off` under the `base` group in JSON.

| Arm | p50 ms | p95 ms | Requests/s | Peak RSS KiB |
|---|---:|---:|---:|---:|
| Release | 176.68 | 406.49 | 19.73 | 109,728 |
| Candidate off | 165.54 | 344.14 | 21.57 | 110,096 |
| Candidate on | 131.05 | 319.65 | 25.21 | 110,036 |

All 864 requests completed. All 576 paired release comparisons matched on request ID, complete response digest and token count. Independent recounts passed with zero budget violations, foreign tenant detections or busy errors. No live memo remained on cached instances. The default-off latency ratios passed the 1.10 ceiling. Enabled median speedup passed narrowly at 1.263×, p95 decreased and peak RSS stayed within the 20% allowance. Results varied by round. In round one off p95 reached 510 ms vs 406 ms on release and enabled p50 improved only about 1.02×. The gate uses medians across trials. These short synthetic reads cannot establish sustained memory usage or production tail latency.

### Financial documents

Six filings yielded nine eligible pairs (up to two queries per filing), 18 alternating-order timed builds. All nine matched exactly on text, messages, tokens used, budget and log. Both arms passed independent token recounts, the 4,000-token bound, source-ID and foreign-decoy checks, and memo cleanup. Timing covers context construction after ingestion.

| Arm | p50 ms | p95 ms | Mean ms |
|---|---:|---:|---:|
| Off | 6,830.88 | 7,981.69 | 6,885.85 |
| On | 2,710.11 | 3,097.46 | 2,748.65 |

Median speedup was 2.52× and p95 fell by 61.2%. Both gates passed. With nine pairs, nearest-rank p95 is the sample maximum. One build per arm per query on a size-selected sample limits generalization.

### Promotion decision

**Hold production promotion.** Local correctness, service, document, runtime and PostgreSQL checks passed within the coverage described here. Representative mixed read/write load and sustained memory qualification remain open. The stress tests check correctness, and peak process RSS in the service trials measures only a short read workload. Keep the cache opt-in and disabled by default.

### Runtime coverage and environment

- All 10 targeted tests passed, including exact parity, bounds, exception cleanup, concurrent mutations and erase checks. No observed stale reads or scope failures.
- Default pytest selection with MCP and local PostgreSQL 16.2 / pgvector 0.6.2 yielded 634 passed, 11 skipped, 16 deselected, one annotation configuration warning. PostgreSQL integration passed including vector and fallback paths. All 16 separately selected stress tests passed.
- Initial skips comprised the NumPy index module, nine optional adapter tests and one opt-in real cross-encoder download. The index module passed all 11 tests with NumPy installed. Separate adapter environments covered all nine optional tests. The combined SDK run passed 17 and skipped CrewAI. The CrewAI run passed nine, skipped eight other adapters and failed one because the default home was read-only. The release reproduced that error and the candidate CrewAI case passed with a writable private home. Only the opt-in cross-encoder download remained unrun. Counts overlap across invocations.
- Linux x86-64, AMD EPYC 7763, two CPU quota, 8 GiB memory limit, Python 3.12.14. Timings used the offline PR #102 environment with tiktoken 0.14.0, model2vec 0.13.0, model2vec-rs 0.6.1, NumPy 2.5.5, tokenizers 0.22.2 and the thread settings below. Runtime tests used a separate environment with pytest 9.2.0, Hypothesis 6.179.0, MCP 2.4.1, psycopg 3.3.11 and the same exact tokenizer version.

## Gates frozen before exact qualification

- No text, message, token, budget, log or usage drift; no foreign-user/session leaks or successful stale reads after deletion; no memo references retained by sessions after build/exception; all bounds and targeted tests pass.
- Run full release runtime test suite with proposed default-off plus targeted tests with flag enabled (including the exact-counter case). Report all failures/skips; use release baseline to distinguish pre-existing failures, do not hide them.
- Exact local o200k_base, 3 isolated process trials: default-off p50 and p95 ratios <=1.10 vs unmodified release, enabled p95 <=1.00 vs flag-off and p50 at least 1.25x faster; compare whole service response digests at identical requests. Repeat with base and patch using same device and counter. No marked increase in whole-process peak RSS (<=20% of flag-off) with payload/accounting bounds validated separately. These are research gates, not SLA guarantees.
- Exact local Potion document parity: every selected pair exactly matches, no counted overrun or scope leak; at least 1.25x median build speedup and p95 no worse than flag-off. Fixed deterministic size-based six-filing cohort, first two QIDs per filing, original verified fixed-chunk FinanceBench mappings; measure latency and parity only, **do not** compute/repeat evidence or QA benchmark scores.
- Postgres integration and representative mixed load/memory qualification when available; do not claim production promotion until all required gates validated. An opt-in draft is not a default rollout. If any gate fails, keep defaults, record reason; do not introduce token-count caching or alter packing in this PR.

## Reproduction in credentialed coding workspace

Use PR102 verified private artifacts; no data movement, model download or API key required. No previous benchmark/QA sweep. Use exact original environment from #102/#107, including Python/package versions and local tokenizer/model. Confirm checksums and network offline. Work in dedicated worktree of this draft; create release base comparison in separate worktree at pinned commit. Use same installed exact tokenizer and identical benchmark script for both releases. Do not merge or change defaults.

```bash
export D=/workspace/pr102-private/dt
export POTION=/workspace/pr102-private/potion
export TIKTOKEN_CACHE_DIR=/workspace/pr102-private/data-gym-cache
export TZ=UTC OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
R=research/2027-01-01-native-render-cache
PRIVATE=/workspace/pr102-private/native-render-cache
mkdir -p "$PRIVATE"
# From proposed PR checkout (PATCH is its absolute path):
export PYTHONPATH=.
python -m unittest discover -s tests -p test_render_cache.py -v
# Follow repository full suite instructions; report failures/skips and Postgres availability.
python -m pytest -q
# BASE must point to unmodified v0.10.0 checkout, PATCH to this draft.
# Rotate order across rounds: base/off/on, on/base/off, off/on/base.
for i in 0 1 2; do
  case "$i" in 0) order="base off on";; 1) order="on base off";; 2) order="off on base";; esac
  for arm in $order; do
    src="$PATCH"; flag="$arm"
    if [ "$arm" = base ]; then src="$BASE"; flag=off; fi
    PYTHONPATH="$src" python "$PATCH/$R/service_bench.py" --counter exact --arm "$flag" --workers 4 --requests 96 --out "$PRIVATE/exact-$arm-$i.json"
  done
done
python "$R/summarize_service.py" --root "$PRIVATE" --counter exact --out "$PRIVATE/exact-service-summary.json"
PYTHONPATH="$PATCH" python "$R/exact_documents.py" --root "$D" --model "$POTION" --out "$PRIVATE/exact-documents"
```

The service benchmark also supports approx/script without a model. The final local trial used the same shell rotation, substituting approx, 96 requests, and script off/on only, 48 requests. Local summary verifies output digest parity and aggregates each of the three trials. For the exact document run the script checks both original mapping hashes, all five pinned model hashes and exact encoding cache hash. It uses the same strict NoMem config as PR102, alternating arm order, one paired context build per mode, no answer/evidence scoring. Do not publish private source content, questions, text, contexts or per-query records; report only aggregate counters, parity, speedup, memory, environment, test summaries and gate decisions. Full runtime/Postgres qualification and exact private dataset results must be committed to this existing PR before any recommendation to enable the cache.
