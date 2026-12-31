---
date: 2027-01-01
author: Saswat Tulo
area: scaling
status: tried
related:
  - PR #101
  - PR #102
  - PR #103
summary: Bounded per-build rendered-line memoization reduces guarded native context build median latency 8.5x on a 39-query sample, with exact output parity.
---

# Bounded context-construction caching

## Motivation
PR #101 identified repeated archival-line rendering as a promising optimization; #102 measured FinanceBench native context p95 near 6 seconds despite search p95 near 14 ms. This study isolates bounded line rendering and exact repeated `count_message` caching from any retrieval or packing-policy change. It extends the prior unbounded line-cache spot check rather than testing a new ranking rule.

No production code changes. Source NoMem v0.10.0 at main e084817b0b43c5903451e8b5cf1ad8fd97deef57. The research wrapper assumes exclusive ownership of the NoMem instance and counter; it is not safe for concurrent sharing and must not be copied directly into a runtime service. Cache keys include the message, timestamp, session, guard/date flags, actual temporal rendering choice, selection-dependent label and conflict note. Exact text keys retain the original token counter behavior, including boundary-dependent tokenization. Cache lifetime is one build, with LRU bounds and explicit cleanup even on failure; accounting is characters, not actual Python heap allocation.

## Method
Pinned LoCoMo (snap-research/locomo commit 3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376, file SHA256 79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4), cached minishlab/potion-base-8M (Model2Vec 0.13.0; tokenizer.json e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50; model.safetensors f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2; config.json 2a6ac0e9aaa356a68a5688070db78fc3a464fefe85d2f06a1905ce3718687553). Python 3.12, single benchmark process, one BLAS/OpenMP thread, UTC, no external calls. Guard on, native fact/annotation/conflict behavior, ApproxCounter, 4K/K200/auto archival. One original-evidence-positive question randomly selected per available conversation/category using fixed seed 2026123101+conversation index (39 total across 10 conversations; one conversation/category had no eligible query). Original evidence, not separately audit-corrected; recall is only an output parity cross-check, not a new full benchmark.

Each query uses the same stored conversation and warm-up search. Four standalone native context build arms in deterministically rotated order: native, line-only cache (1,024 entries, 512 Ki characters accounting), token-count-only cache (256 entries, one Mi character accounting), both. No retrieval candidate sharing across arms, no candidate reordering, no changes to budget/guard, no paid calls. Compare exact text, structured messages, counted tokens, budget and every log entry. Timing includes search and native packing, not ingestion/model load. Results are local descriptive comparative timings, not production service latency.

## Results

| Arm | Build p50 ms | Build p95 ms | Mean ms | Mean counted tokens | Mean evidence recall |
|---|---:|---:|---:|---:|---:|
| Native | 1,384.37 | 1,907.04 | 1,401.45 | 3,970.92 | 79.06% |
| Bounded line cache | 162.96 | 301.30 | 177.61 | 3,970.92 | 79.06% |
| Exact token-count cache | 1,357.82 | 2,036.05 | 1,428.97 | 3,970.92 | 79.06% |
| Combined | 163.77 | 266.09 | 185.61 | 3,970.92 | 79.06% |

156 builds, 117 paired exact output/log comparisons, zero observed counted budget overruns. Line-only median 8.49x speedup, p95 6.33x, mean 7.89x. Combined has a lower sampled p95 but higher mean and nearly identical median; the sample is too small to establish a tail benefit. Line-only recorded 2,565,519 hits, 7,666 misses, zero evictions, max accounted characters 84,886. Count-only 4,521 hits and 35,149 misses, 32,358 evictions; max accounted characters 1,048,576. ApproxCounter has inexpensive arithmetic, so count caching alone did not help. Do not extrapolate this to an exact BPE tokenizer without measurement.

Three unit tests passed (bounded eviction, cleanup after failure, exact parity across 24 authored configurations with 72 paired comparisons covering two counters, guard on/off, update label on/off, three budgets, conflict/date examples, cross-session history and working memory). These use native retrieval with no neural model. No full production test suite was run, no concurrency benchmark, no real exact-counter run, no finance/legal latency re-run.

## Decision
Prioritize a **separate implementation proposal** for bounded native per-build line caching, not the research monkeypatch. Use per-call state protected by the existing build lock or explicitly pass a render memo into the archival renderer; never retain raw messages across builds, users or sessions. Validate native runtime suite, exact provider tokenizer, mixed scripts, conflict/guard/summary/strict budget parity, concurrent service calls, memory and latency under load, and at least one document corpus before shipment. Leave repeated count cache out of initial implementation unless exact-counter evidence justifies it. No retrieval or packing policy is proposed here. Evidence-aware packing remains an independent research question.

## Reproduction
Run from repository root with approved local pinned model and dataset paths (private scratch):

```sh
export PYTHONPATH=. TZ=UTC OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
D=research/2026-12-31-context-cache
python "$D/test_cache.py"
python "$D/bench.py" --data "$LOCOMO_JSON" --model "$POTION_DIR" --out "$SCRATCH/cache-approx" --counter approx
```

Model2Vec 0.13.0, NumPy 2.6.0 and tokenizer 0.23.3 were available through the previous pinned local environment dependencies. Only metric rows and summary included. No conversation text or prompts, credentials, or API requests. No new QA score is claimed.
