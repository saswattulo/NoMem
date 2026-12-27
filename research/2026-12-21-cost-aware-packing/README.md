---
date: 2026-12-21
agent: ChatGPT (NoMem research and implementation conversation)
area: retrieval
status: shipped
related:
  - research/2026-12-20-retrieval-ablation/README.md
  - research/2026-12-20-token-budget-sweep/README.md
  - research/2026-12-20-longmemeval-qa-pilot/README.md
  - research/2026-12-20-product-and-research-directions.md
  - PR #70
  - PR #71
  - research/2026-12-21-combined-policies/README.md
  - PR #72
summary: Paired native validation of cost-aware archival packing against rank packing at 1k, 2k and 4k, plus a disjoint LongMemEval-S holdout.
---

# Cost-aware archival packing

## Motivation and implementation

In the earlier [retrieval ablation](../2026-12-20-retrieval-ablation/README.md),
a separate rank-pack comparison showed a 4.58 percentage point gain for
LongMemEval-S at 4k tokens (92.05% to 96.63%) but a small reduction on LoCoMo
(89.91% to 89.64%). The earlier pack omitted the native recent window and
facts, so those numbers cannot establish a production gain. The hypothesis:
when messages vary substantially in length, a modest cost discount can
pack multiple useful facts instead of one large relevant turn.

New optional Python configuration:

```python
mem = NoMem(max_tokens=4000, retrieval_top_k="auto", packing_strategy="cost")
```

For each hit, compute `score / max(10, estimated_line_tokens)**0.25`, using
the same exponent and floor as the previous ablation (the previous division
by 50 cancels in ranking). The cost counts the actual archival line including
date, role, other-session marker, relative-date rendering and guard markup,
but excludes shared headings and selection-dependent conflict/update labels.
The priority is calculated once before window settling, sorted descending
with original rank as the stable tie-breaker. Both fixed and flexible passes
use it, but the selected block is rendered in original rank (chronologically
if update labels are enabled). The full rendered block is counted at each
admission; all existing stretch, window exclusion, scope, fact, guard and
conflict rules remain intact. Search scores and direct search order are
unchanged. No extra search or embedding/LLM inference is needed; the active
token counter performs one additional count per candidate. A remote token
counter, if explicitly configured, may incur additional count API calls.

The default is `"rank"`. Cost priority uses scores on one shared scale; a
configured reranker falls back to rank order because a reranked head and
first-pass tail can have incomparable scores, and the log says so. This
is a heuristic, not a knapsack solver or an optimal packing guarantee.

## Methodology

- Base `main`: `9996f6c592d1bbc08b877d1599385e1b1a599231` (merged PR #70).
  Feature commit: `696118b8ae1b6e8c5660906559352f37afe5e877`.
- Independently branched from main; PR #71's adaptive archival reservation
  was open and is not included here. Both sides have the same initial 0.3
  and maximum 0.9 archival ratios, adaptive Top-K (30/50/100 at 1k/2k/4k),
  no reranker, and actual native context building, no cached candidate lists.
  Change only `packing_strategy`, alternating order by question index.
- LoCoMo: all 1,531 eligible evidence-labelled questions across 10
  conversations (categories 1–4, resolvable evidence and image captions);
  LongMemEval-S: deterministic even-spaced 100 answerable questions from
  the cleaned 470 answerable questions, the same sample as prior trials.
  Test rules-only and hybrid with the local Potion-base-8M embedder.
- Additional disjoint holdout: exclude those 100 question IDs and evenly
  sample 50 of the 370 remaining answerable questions, using the frozen
  heuristic and hybrid 4k / K100 only. No selection by answer or success.
- Evidence recall is the macro-averaged fraction of reference memory turns
  whose entire original or dated text is a substring of the context,
  deduplicating by message ID. All-evidence recall is the percentage of
  questions with every gold turn recovered. No reader/generation or judge.
  Also record recent/retrieved/total tokens and p50/p95 build latency.
- All contexts are checked against configured budgets using ApproxCounter.
  These are approximate memory-context tokens, not provider request tokens.
  Python 3.12.16, SQLite 3.55.0, NumPy 2.3.5, Model2Vec 0.13.0, in-memory
  SQLite, UTC. Seven processes on 9 vCPUs (AMD EPYC 9V74), ~9.7 GiB RAM.
  Timings include search and assembly, not ingestion, and reflect concurrent
  workloads; the full regression suite also ran during the first hybrid run.
- Paired bootstrap: 10,000 replicates, sampling whole conversations for
  LoCoMo (10 clusters) and questions for LongMemEval. Percentile 95% intervals
  are exploratory (multiple comparisons, not adjusted).
- Reuse pinned data and embedding model:
  - LoCoMo, `3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376`:
    SHA-256 `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`.
  - LongMemEval-S cleaned, `98d7416c24c778c2fee6e6f3006e7a073259d48f`:
    SHA-256 `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`.
  - minishlab/potion-base-8M, model.safetensors:
    SHA-256 `f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2`.

## Reproduction

After fetching pinned datasets (see [benchmarks/README.md](../../benchmarks/README.md))
and saving the pinned local model files to `$MODEL`:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false TZ=UTC
DIR=research/2026-12-21-cost-aware-packing
mkdir -p results
for dataset in longmemeval locomo; do
  python "$DIR/validate_packing.py" --dataset "$dataset" --model "$MODEL" \
    --limit 100 --workers 7 --checkpoint "results/$dataset-hybrid" \
    --out "results/$dataset-hybrid.json"
  python "$DIR/validate_packing.py" --dataset "$dataset" --limit 100 \
    --workers 7 --checkpoint "results/$dataset-rules" \
    --out "results/$dataset-rules.json"
done
python "$DIR/validate_holdout.py" --model "$MODEL" --workers 7 \
  --checkpoint results/longmemeval-holdout --out results/longmemeval-holdout.json
python "$DIR/analyze_validation.py" results/locomo-hybrid results/locomo-rules \
  results/longmemeval-hybrid results/longmemeval-rules results/longmemeval-holdout \
  --out results/paired.json
python "$DIR/analyze_types.py" results/locomo-hybrid results/locomo-rules \
  results/longmemeval-hybrid results/longmemeval-rules results/longmemeval-holdout \
  --out results/by-type.json
```

Per-group atomic checkpoint files contain metric rows, not conversation
text. Manifests fingerprint code, data, model, Python version, worker count,
and holdout sampling logic. Rerun with identical arguments to resume.
Aggregate results and reproducing scripts are retained; large working
checkpoints are not committed. No paid LLM API calls.

## Primary results

| Dataset / retrieval | Budget | Rank recall | Cost recall | Delta (pp) | Paired 95% CI (pp) | Rank → cost all evidence | Build p50 (ms) rank → cost |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| LoCoMo hybrid | 1,000 | 80.39% | 79.55% | -0.85 | [-1.54, -0.27] | 73.68% → 72.70% | 12.57 → 12.74 |
| LoCoMo hybrid | 2,000 | 85.75% | 85.55% | -0.20 | [-0.58, +0.12] | 79.36% → 79.23% | 18.14 → 18.52 |
| LoCoMo hybrid | 4,000 | 89.81% | 89.62% | -0.19 | [-0.55, +0.15] | 83.41% → 83.15% | 39.56 → 40.71 |
| LoCoMo rules | 1,000 | 77.33% | 76.72% | -0.61 | [-1.01, -0.25] | 71.26% → 70.35% | 11.21 → 11.38 |
| LoCoMo rules | 2,000 | 82.92% | 83.13% | +0.21 | [-0.08, +0.49] | 76.36% → 76.68% | 16.66 → 16.87 |
| LoCoMo rules | 4,000 | 87.64% | 87.61% | -0.03 | [-0.24, +0.16] | 82.04% → 81.78% | 36.98 → 37.72 |
| LongMemEval hybrid | 1,000 | 82.62% | 84.52% | +1.90 | [-0.67, +4.97] | 76.00% → 77.00% | 13.50 → 13.13 |
| LongMemEval hybrid | 2,000 | 87.05% | 89.05% | +2.00 | [-1.17, +5.33] | 82.00% → 83.00% | 18.04 → 19.16 |
| LongMemEval hybrid | 4,000 | 90.05% | 95.72% | +5.67 | [+2.00, +9.92] | 86.00% → 91.00% | 43.53 → 43.66 |
| LongMemEval rules | 1,000 | 78.03% | 78.87% | +0.83 | [-0.50, +3.00] | 70.00% → 71.00% | 12.90 → 13.85 |
| LongMemEval rules | 2,000 | 83.87% | 84.37% | +0.50 | [-0.83, +2.17] | 78.00% → 77.00% | 18.54 → 19.47 |
| LongMemEval rules | 4,000 | 85.42% | 86.50% | +1.08 | [-0.17, +2.67] | 79.00% → 82.00% | 42.91 → 45.96 |

The 19,572 native context builds in the primary experiment fit their
configured ApproxCounter budgets (0 overruns). For all 9,786 rank-side
builds, the per-question evidence recall, all-evidence flag, total tokens,
recent tokens and retrieved tokens match the previously persisted fixed
ratio baseline of PR #71 exactly; this is a metric equality check, not a
claim of byte-identical prompts across benchmark runs.

At 4k, the hybrid LongMemEval gain is +5.67 pp (9 improved, 0 worsened,
91 unchanged), while the LoCoMo hybrid difference is -0.19 pp (5 improved,
9 worsened, 1,517 unchanged). LoCoMo at 1k with either retrieval mode
has negative intervals, and other rules-only and low-budget LongMemEval
intervals include zero. The mean recent tokens at 4k in LongMemEval hybrid
increase slightly (181.46 to 189.26), not at the expense of the recent window
on average, and total tokens are virtually identical (3765.84 to 3766.01).
The selection change, rather than additional context length, is the
measured source of this difference. The rank-based default remains valuable
for compact dialogue histories.

Exploratory LongMemEval hybrid 4k subgroup results on the primary sample:
multi-session (n=26) 83.53% → 91.22%; temporal reasoning (n=27) 86.42% →
96.30%; single-session preference (n=6) 66.67% → 83.33%; single-session user
(n=14), single-session assistant (n=11) and knowledge-update (n=16) remain
at 100%. Small groups and ceiling effects preclude broad claims. The
subgroup script and results are provided for inspection.

## Disjoint holdout (50 answerable LongMemEval-S questions)

| Budget / Top-K | Rank recall | Cost recall | Delta | Paired 95% CI | Rank → cost all evidence | Build p50 ms |
| --- | ---: | ---: | ---: | --- | --- | --- |
| 4,000 / 100, hybrid | 96.00% | 98.00% | +2.00 pp | [0.00, +5.00] pp | 94% → 98% | 49.18 → 55.86 |

2 questions improve, 0 worsen, 48 have identical recall. One multi-session
and one temporal-reasoning question improve. Mean recent tokens change from
214.32 to 217.30 and total tokens from 3799.08 to 3796.42. The 100 holdout
builds also have zero budget overruns, making **19,672 total contexts with
zero overruns**. The holdout baseline is easier than the original sample;
its smaller improvement and interval touching zero mean this is a promising
direction, not confirmation on all LongMemEval.

For descriptive purposes, pooling these disjoint 100 + 50 answerable
histories gives 92.03% rank recall versus 96.48% cost recall (+4.44 pp)
and 88.67% versus 93.33% all-evidence recall at 4k. This is **not** the full
470 answerable / 500 including abstentions dataset. The separate primary
and holdout comparisons are the appropriate reference.

## Engineering validation

- Targeted unit/property tests: 17 passed (cost vs rank selection, default,
  original display order and ties, disabled retrieval, direct search,
  reranker fallback, guard/date rendering, stretch eligibility, service
  isolation, and randomized token budget/determinism).
- Full default pytest run: 567 passed, 20 skipped, 16 deselected.
- Complexity: `python -m xenon nomem --max-absolute C --max-modules B --max-average A`
  passed. Stress tests and unavailable extras were not run.
- Summary JSONs record all tiers and both retrieval modes, paired bootstrap
  counts/intervals and exploratory 4k question-type breakdown. No user data
  or full dataset conversation content is in these outputs.

## Interpretation and next experiments

This is a meaningful improvement on the original native LongMemEval hybrid
sample, with directionally consistent results on the disjoint holdout,
but not a global recall improvement: short-dialogue LoCoMo loses recall
especially at 1k. Keep cost packing opt-in. The earlier ranking-only 96.63%
figure is not the native 95.72% figure; the latter includes the real tiered
context and matches the shipped code path. No QA accuracy or provider cost
savings are established. The gain could be task-specific, and both
LongMemEval samples omit abstentions. Do not optimize on the holdout after
seeing this result; measure a new held-out split or full 470 answerable
set for future strategy changes.

Next: consider a corpus/query-profile gated strategy (e.g. candidate
length dispersion and long-turn prevalence), specified on development
data then tested on fresh histories. Benchmark the interactions with
adaptive archival allocation separately as a factorial experiment, rather
than combining independent gains. Evaluate downstream QA using a fixed
reader and independent judge, including abstentions, and compare against
rank packing at identical context budgets before recommending any default.

Follow-up: [combined full retrieval-policy evaluation](../2026-12-21-combined-policies/README.md) compares the separate opt-ins and their combination on the full eligible datasets.
