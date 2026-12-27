---
date: 2026-12-21
agent: Claude (project thread "Benchmark NoMem at larger LoCoMo context budgets")
area: benchmarks
status: tried
related:
  - research/2026-12-20-token-budget-sweep/README.md
  - research/2026-12-20-retrieval-ablation/README.md
  - research/2026-12-05-locomo-failure-analysis/README.md
summary: Paid LoCoMo LLM-judged QA sweep across 4 budget/retrieval-depth configs (2K/K50, 4K/K100, 4K/K200, 8K/K200); J peaks at 4K/K200 (78.5) and *drops* at 8K/K200 (77.4) despite the larger budget.
---

# NoMem LoCoMo budget/retrieval-depth QA sweep — December 21, 2026

## Scope

Goal (Saswat's ask): find out whether NoMem's own LoCoMo J score can be
pushed higher by trading context budget and retrieval depth against each
other, using the *same* canonical harness as the existing headline numbers
(`benchmarks/qa_bench.py`, Mem0's own `ANSWER_PROMPT`/`ACCURACY_PROMPT`,
`gpt-4o-mini` answer+judge, temperature 0, LoCoMo categories 1-4, captions
on, pinned dataset commit `3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376`). This
is **not** a Mem0 comparison — only NoMem's `build_context()` ("nomem"
system) was evaluated, per the plan's explicit instruction.

`benchmarks/qa_bench.py` had no CLI flag for `retrieval_top_k` or the
ranker candidate pool; both were threaded through in
[PR #76](https://github.com/saswattulo/NoMem/pull/76) as `--retrieval-top-k`
and `--search-pool` (defaults unchanged, so the canonical 1K run is
byte-identical). This sweep is the first use of those flags.

All 4 configs: 10 conversations, 1,540 questions (categories 1-4, same
denominator as every other J/F1 number in this repo — the 1,531/1,533
figures elsewhere are from an unrelated evidence-recall sub-analysis with a
different, stricter question filter).

| Run | Budget | retrieval_top_k | search pool (`RetrievalConfig.pool`) |
|---|---:|---:|---:|
| R1 | 2,000 | 50  | 100 |
| R2 | 4,000 | 100 | 100 |
| R3 | 4,000 | 200 | 200 |
| R4 | 8,000 | 200 | 200 |

`archival_ratio="auto"`, `archival_max_ratio=0.9`, `packing_strategy="rank"`,
`Model2VecEmbedder` (potion-base-8M), exactly as in Saswat's template.

## Method

- Phase 1/2 (free, no LLM calls): `qa_bench.py --stage contexts` for all 4
  configs. No budget violations in any config (max context tokens always
  equalled the budget exactly, 0/1,540 over).
- Phase 3 (paid): `qa_bench.py --systems nomem --provider openai --batch`
  per config, sequentially (R1 → R2 → R3 → R4), using the OpenAI Batch API
  (half-price, `qa_cache.jsonl` already dedupes repeated question/context
  pairs across configs). Real token usage/cost was computed by summing
  each batch's own output-file `usage` fields directly via the OpenAI API,
  not from the harness's own `llm_usage` summary (that figure only reflects
  whichever single process last ingested a batch; this run was interrupted
  and resumed several times by the hosting environment's own container
  lifecycle, which does not preserve non-tracked background processes
  between agent turns — a harness-runtime quirk, unrelated to NoMem).

## Results

| Config | J | Single-hop | Multi-hop | Temporal | Open-domain | F1 | Avg context tokens | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Historical 1K (build_context, PR #51) | 74.9 | 84.7 | 56.0 | 75.7 | 41.7 | 54.4 | ~1,000 | — |
| R1 — 2K / K50 / pool100  | 77.4 | 86.1 | 61.0 | 77.9 | 47.9 | 55.9 | 1,972 | $0.33 |
| R2 — 4K / K100 / pool100 | 78.0 | 85.7 | 63.1 | 78.8 | 51.0 | 55.5 | 3,975 | $0.52 |
| R3 — 4K / K200 / pool200 | **78.5** | 86.4 | 65.3 | 78.8 | 46.9 | **56.3** | 3,970 | $0.52 |
| R4 — 8K / K200 / pool200 | 77.4 | 85.7 | 65.6 | 73.5 | 52.1 | 55.0 | 7,974 | $0.96 |

Total paid-stage cost: **$2.33** (Batch API, gpt-4o-mini), against the
$2.65 pre-run estimate and the $10 available credit.

## Findings

1. **All three new configs clearly beat the 1K baseline** (77.4-78.5 vs
   74.9 J), consistent with the existing `retrieval_top_k`/budget tuning
   decisions already in `docs/decisions.md` — more budget and deeper
   retrieval help, as expected.
2. **J plateaus, then regresses, past 4K.** R2 → R3 (same 4K budget, K100 →
   K200) is a real gain concentrated in multi-hop (63.1 → 65.3); R3 → R4
   (same K200, 4K → 8K budget) is a **regression** (78.5 → 77.4), driven
   almost entirely by temporal questions (78.8 → 73.5). Single-hop and
   open-domain are flat or noisy across all 4 configs. This is the
   opposite of what more context "should" do, and matches the lost-in-the-
   middle-style failure pattern noted in earlier research
   (`2026-12-05-locomo-failure-analysis`): at 8K the model has much more
   context to search through for the same evidence, and temporal reasoning
   in particular seems to suffer when the relevant dated turn is buried
   further from either end of a much longer prompt.
3. **Best config measured: R3 (4K budget, retrieval_top_k=200, pool=200).**
   Highest J (78.5) and F1 (56.3) of the four, at the same per-question
   cost as R2 ($0.52) and a quarter of R4's ($0.96) for a *better* score.
4. Real per-token cost came in well under the pre-run ApproxCounter-based
   estimate (actual GPT tokenizer counts fewer tokens per character than
   the 4-chars/token heuristic for this prompt), and batching's cross-run
   cache hits (many easy questions produce byte-identical judge calls
   across configs) further cut cost below the naive per-config estimate.

## Caveats

- Single run per config, not repeated/bootstrapped; the R3 vs R4 gap
  (78.5 vs 77.4, about 15-16 questions' worth of difference out of 1,540)
  is suggestive but not large enough to rule out run-to-run noise without
  a paired significance test (the existing LoCoMo J bootstrap CIs in
  `nomem-qa-accuracy` memory/`docs/research.md` are roughly ±2-3 points at
  this question count).
- Only the `nomem` (`build_context()`) system was evaluated, per the task's
  explicit scope; `nomem-search` (direct packed search, bypassing
  `build_context`) contexts were generated for free in Phase 1/2 but never
  sent to the paid LLM stage.
- No per-question failure analysis was done this round (time-boxed); the
  temporal regression at 8K is a strong candidate for the next failure-
  analysis pass (see `research/2026-12-05-locomo-failure-analysis/`).
