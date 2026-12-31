# Benchmarks: canonical current numbers

**These are the numbers to cite.** They come straight from
`docs/_accuracy_table.md` / `docs/_comparison_table.md` (shared snippets
included into the README, `docs/benchmarks.md` and `docs/comparison.md`, so
there is one source of truth instead of three), `docs/scaling.md`,
`docs/performance.md` and `docs/decisions.md`. This file is regenerated
alongside every release (see the release checklist in `docs/releasing.md`)
— if you are reading this after a new release, check those source files
for anything newer before using a number from here.

As of this writing: NoMem 0.10.0, which ships `guard_memories=True` by
default, a refusal to bind an insecure host with no key, and per-user
fact/conflict caps — none of which change the numbers below (every
benchmark harness passes `guard_memories=False` explicitly, and the caps
are far above benchmark scale). Default-config J scores were measured
after the robustness PRs through #50 (Unicode normalization, negation-aware
slots, contradiction rules round three, thread safety/WAL, server tenancy,
fuzz/stress fixes). Mem0 rows are `mem0ai` 2.2.1 (open source).

## Answer accuracy (LLM-judged "J" score)

gpt-4o-mini answers and judges, 1,000-token context budget, one run at
temperature 0. **The LLM is only in the benchmark harness** — NoMem itself
makes no LLM calls to produce these contexts.

| System | LLM calls to store | LoCoMo J (1,540 q) | LongMemEval (500 q) |
| --- | --- | --- | --- |
| **NoMem** search, packed | none | **75.4** (95% CI 73.2-77.5) | **76.0** (72.2-79.6) |
| **NoMem** `build_context()` | none | 74.9 (72.7-77.1) | 74.2 |
| Mem0 OSS, `infer=True` (its normal LLM pipeline) | 1 per `add` (3,011 calls, $2.34) | 69.4 (67.1-71.8) | not run (would cost ~$210) |
| Mem0 OSS, `infer=False` (raw turns, no LLM) | none | 60.9 (58.4-63.4) | 70.4 (66.4-74.4) |
| No memory at all | none | 3.1 | 9.2 |

Ranges are 95% confidence intervals from a paired bootstrap over questions
(`benchmarks/bootstrap_ci.py`). On LoCoMo, NoMem search leads Mem0
`infer=True` by **+6.0 points (95% CI +3.7 to +8.4)**; `build_context()`
leads by **+5.5 (+3.1 to +7.9)**. On LongMemEval, the only comparison run is
against Mem0 `infer=False` (`infer=True` was not run there — it would cost
roughly $210, one LLM call per turn over ~247k turns): **+5.6 (+1.8 to
+9.6)**. The "no memory" row (3.1 / 9.2) establishes that these questions
genuinely require memory, not just a capable reader model.

**Always say which Mem0 mode a number is against.** `infer=True` is Mem0's
normal pipeline (an LLM call on every write); `infer=False` stores raw
turns with no LLM call. The primary, headline comparison is against
`infer=True`.

### LoCoMo by question type (NoMem search vs. Mem0 `infer=True`)

| Type | NoMem | Mem0 `infer=True` | Statistically significant? |
| --- | --- | --- | --- |
| Single-hop | **84.7** | 73.8 | Yes — clearly ahead (+10.8, 95% CI +7.8 to +13.9) |
| Temporal | **77.9** (`build_context` 75.7) | 75.4 | No — ahead, within noise |
| Multi-hop | 56.0 | **56.4** | No — within noise |
| Open-domain | 42.7 | **49.0** | No — Mem0 ahead, within noise |

Only the overall lead and the single-hop lead are statistically clear.
Multi-hop, temporal and open-domain differences are within noise and should
not be reported as wins or losses either way. The temporal result is a
story in its own right — see [05-timeline.md](05-timeline.md) — because it
closed a 7-point gap using date-resolution rules alone, with no LLM.

## Opt-in: larger budget, deeper retrieval

The numbers above are the 1,000-token default. A separate, one-off sweep
(not a new default, not re-validated on LongMemEval) tried larger context
budgets together with deeper retrieval on LoCoMo, using `qa_bench.py`'s
`--retrieval-top-k`/`--search-pool` flags (PR #76):

| Budget | `retrieval_top_k` / pool | LoCoMo J | F1 |
| --- | --- | --- | --- |
| 1,000 (default) | 30 / 100 | 74.9 | 54.4 |
| 2,000 | 50 / 100 | 77.4 | 55.9 |
| 4,000 | 100 / 100 | 78.0 | 55.5 |
| **4,000** | **200 / 200** | **78.5** | **56.3** |
| 8,000 | 200 / 200 | 77.4 (regresses) | 55.0 |

J improves with budget and retrieval depth up to 4,000 tokens, peaks at
`retrieval_top_k=200`, then *drops* at 8,000 tokens — almost entirely a
temporal-category regression (78.8 to 73.5), a lost-in-the-middle-style
effect rather than a bug. This sweep didn't set `archival_ratio`, so it
ran at the constructor's 0.3 default throughout. The opt-in
`NoMem.deep_retrieval()` preset ships the best config above (4,000 tokens,
`retrieval_top_k=200`, pool 200) plus `archival_ratio="auto"`, which
wasn't part of this sweep. Scored on its own on 2026-12-26: **77.92 J,
56.22 F1** — essentially flat vs. the 78.5/56.3 above. Plain `NoMem()`
still defaults to the 1,000-token config above.
Full methodology:
[research/2026-12-21-locomo-budget-qa-sweep.md](https://github.com/saswattulo/NoMem/blob/main/research/2026-12-21-locomo-budget-qa-sweep.md),
[research/2026-12-26-deep-retrieval-qa-run/](https://github.com/saswattulo/NoMem/blob/main/research/2026-12-26-deep-retrieval-qa-run/README.md).

## Retrieval-only metrics (no LLM on either side)

Recall@5 asks whether the single evidence turn is among the top 5 search
results; context recall asks whether it survives into the final
1,000-token budgeted context. These are free (no API calls) and are run on
every change via `benchmarks/run_all.py`.

| Same questions, no LLM on either side | NoMem | Mem0 (OSS, `infer=False`) |
| --- | --- | --- |
| LoCoMo search recall@5 (potion-base-8M) | **62.3%** | 55.9% |
| LoCoMo search recall@5 (bge-small) | **63.9%** | 59.1% |
| LongMemEval session recall@5 | **92.5%** | 92.2% |
| LongMemEval turn recall@5 | **78.7%** | 69.0% |
| Write latency, p50, on disk | **2.7 ms** | 6.5 ms |
| Search latency (k=10), p50, on disk | **2.8 ms** | 12.7 ms |
| LLM calls per write, as normally used | **0** | 1 (Mem0's default `infer=True`) |

A recall@5 in the 60s still yields 75.4 answer accuracy because the context
an app hands its model packs roughly 30 matches into 1,000 tokens, and the
evidence turn reaches that final context about three times in four. With
the optional cross-encoder reranker on, LoCoMo recall@5 rises to 68.2% and
context recall to 80.5% (see
[02-retrieval-and-reranking.md](02-retrieval-and-reranking.md)).

## Latency, footprint and cost (one LoCoMo conversation, 419 turns, on disk, 4 CPUs)

| | NoMem (default, Model2Vec) | NoMem (keyword only) | Mem0 `infer=False` | Mem0 `infer=True` |
| --- | --- | --- | --- | --- |
| `add` p50 | **2.7 ms** | 2.6 ms | 6.5 ms | **1,385 ms** |
| `search(k=10)` p50 | 2.8 ms | 2.0 ms | 12.7 ms | 24.2 ms |
| Question to 1,000-token context, p50 | 8.8 ms | 7.6 ms | 18.3 ms | 30.3 ms |
| Ingest the whole conversation | 1.3 s | 1.1 s | 3.5 s | **10.2 min** |
| RAM after the run | 137 MB | 45 MB | 330 MB | 333 MB |
| Disk per stored turn | 2.5 KB | 1.1 KB | 4.7 KB | 8.1 KB |
| LLM calls | 0 | 0 | 0 | 419 (one per `add`) |
| API cost per 1,000 adds | **$0** | $0 | $0 | **$0.77** ($1.30 without prompt caching) |

NoMem writes roughly 500x faster than Mem0 running its LLM, uses under half
the RAM, about a third of the disk, and has no per-write API cost. At
gpt-4o-mini prices, a million turns through Mem0's LLM path would cost
about $770; NoMem's per-write cost is CPU time only (the same 419 turns
took 2.6 CPU-seconds total). Measured 2026-11-30 with
`benchmarks/perf_bench.py`; see `docs/performance.md` for full methodology
including the ten-conversation run and the breakdown of what Mem0's LLM
calls cost token-by-token.

## Scale: one user, 100,000 real messages

`benchmarks/scale_bench.py`, LongMemEval haystack turns, real dates, 4 CPUs:

| At 100,000 messages | Before the scaling work (2026-12-01) | Current |
| --- | --- | --- |
| `search(k=10)` p50 / p95 | 93 / 202 ms | **34 / 59 ms** |
| `build_context` p50 / p95 | 215 / 342 ms | **55 / 78 ms** |
| Peak RSS of a reading process | 1,310 MB | **252 MB** |
| First query after opening (load vectors) | 3.2 s | **0.6 s** |
| Writes per second near 100k | 59 | **135** |
| Retrieval results | | identical (same recall to the decimal) |

Vector search was never the bottleneck here (an exact scan of 100k
256-dimensional vectors takes 2-3 ms); the gains came from SQLite query
patterns, not the vector index. See
[02-retrieval-and-reranking.md](02-retrieval-and-reranking.md#re-indexing-as-data-grows)
and `docs/scaling.md` for where the time went and the IVF index that takes
over above 200,000 vectors per scope.

## Contradiction and negation detection

Measured on sealed held-out sets, written and committed before the rule
changes they test (see [03-conflict-resolution.md](03-conflict-resolution.md)
for the full methodology and history):

| Set | Caught | False flags |
| --- | --- | --- |
| Round-two held-out set (30 updates + 30 look-alikes, PR #40) | **21 / 30** (was 14/30) | **0 / 30** |
| Negation held-out set (20 negated updates + 20 look-alikes, PR #42) | **19 / 20** (was 2/20) | **0 / 20** |
| Safety-slot pairs (8 cases) | 7 / 8 | 0 |
| Real LoCoMo chat (5,882 turns) | 3 pairs flagged | — |

## Latest-mention labels (opt-in, off by default)

Measured with gpt-4o-mini answering and judging, 1,000-token contexts,
packed search:

| | Off | On |
| --- | --- | --- |
| LongMemEval knowledge-update (78 q) | 75.6 | **84.6** |
| LongMemEval multi-session counting (133 q) | **66.2** | 63.2 |
| LongMemEval, all 500 | 76.0 | 76.8 (95% CI of the change -1.8 to +3.6) |
| LoCoMo open-domain (96 q) | **46.9** | 42.7 |
| LoCoMo, all 1,540 | 74.2 | 73.8 (95% CI -1.8 to +1.0) |

Net effect across both datasets is not statistically significant either
way; it helps knowledge-update questions and hurts counting questions,
which is why it ships opt-in (`NoMem(update_labels=True)`) rather than as
the default.

## Caveats to carry into any public claim

- **One run, one judge.** All "J" scores are a single run with gpt-4o-mini
  as both reader and judge; confidence intervals are over questions, not
  over repeated runs or different judge models.
- **Mem0 OSS only, not Mem0's managed platform.** Mem0 reports higher
  numbers for its hosted platform at a much larger token budget (~7,000
  tokens vs. NoMem's 1,000); those numbers are not comparable to anything
  here.
- **LoCoMo has known gold-label errors** — an independent audit found
  roughly 99 of 1,540 gold answers wrong, capping the maximum possible
  score around 93.6%, and the gpt-4o-mini judge is lenient with vague
  answers.
- **English only** — the annotation rules, date rules and scope-cue rules
  are English-specific; Unicode normalization (PR #43) makes other scripts
  searchable but does not extend the English-specific annotation rules to
  them.
- Never write "state of the art," "beats Mem0 on every category" (open
  domain is behind, several categories are within noise), or compare
  against Mem0's managed-platform numbers.
