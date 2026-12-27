---
date: 2026-12-20
agent: ChatGPT (NoMem research and implementation conversation)
area: retrieval
status: shipped
related:
  - research/2026-12-20-retrieval-ablation/README.md
  - research/2026-12-20-longmemeval-qa-pilot/README.md
  - PR #70
  - research/2026-12-21-combined-policies/README.md
  - PR #71
summary: Paired evaluation of opt-in query-aware initial archival reservation, with adaptive Top-K held constant.
---

# Adaptive archival allocation

## Motivation and policy

The earlier fixed-reservation ablation found that increasing the initial
archival ratio from 30% to 90% at K=100 and 4k tokens changed LoCoMo
evidence recall from 89.81% to 90.07%, but LongMemEval-S sampled evidence
recall from 90.05% to 89.55%. Longer assistant turns in LongMemEval make short-
message-heavy retrieval a poor universal assumption. The existing flexible
packer already stretches the 30% reservation for direct matches up to its
90% default maximum; most gains from deeper retrieval were already captured
by the adaptive Top-K implementation (PR #70).

This follow-up implements an **opt-in** `archival_ratio="auto"`. Before
examining follow-up results, the controller was specified as follows:

- Base initial reservation: min(0.30, archival_max_ratio) of the tokens
  remaining after core, facts, and summary reservation.
- Consider a higher initial reservation only if more than 2,000 tokens
  remain and there is room below the configured maximum.
- In the first five already-fetched hits, require at least three
  direct matches, including the best hit, outside the recent window that
  the baseline slice would leave, each costing at most 64 message tokens
  under the active counter.
- When these conditions hold, set the initial reservation to at most 90%
  of the remaining budget, bounded by archival_max_ratio. Otherwise keep
  the base. Existing stretching rules, exact packing costs, model-free
  operation, and the recent-window consistency logic remain in force.
- Log the chosen, base and maximum token allocations; do not change the
  numeric defaults, rankers, candidate count, or direct search.

These thresholds are an untuned heuristic, motivated by prior results, not
a statistically validated optimal policy. A larger reservation may increase
evidence recall at the expense of recent turns. The policy is intentionally
opt-in and does not require the independently opt-in automatic Top-K mode.

## Methodology

Base main: `9996f6c592d1bbc08b877d1599385e1b1a599231` (merged PR #70).
Implementation: `2b6870638377e9717ad8e4d5555a39d48ccf3a60`.
Both sides use `retrieval_top_k="auto"` (30/50/100 at 1k/2k/4k);
both keep `archival_max_ratio=0.9`. Compare the numeric initial ratio 0.3
against "auto" using actual native `build_context` (no cached hits).
Alternate policy order by question index. Same pinned datasets and
Model2Vec weights as the prior ablation; `ApproxCounter`, UTC, SQLite
in-memory, Python 3.12.16, NumPy 2.3.5, Model2Vec 0.13.0. Seven worker
processes on 9 vCPUs (AMD EPYC 9V74). LoCoMo uses all 1,531 eligible
questions (categories 1–4, resolvable evidence, captions included);
LongMemEval-S uses the same deterministic sample of 100 answerable
questions, not the complete test set. Two retrieval modes: rules-only
and hybrid (the pinned Model2Vec Potion model). Evidence recall is the
mean fraction of reference turns whose raw or date-resolved text occurs
in the final context, deduplicated by message ID. This is not QA accuracy.

The script asserts every reported context is within its configured budget
and automatic effective reservation is between base and maximum. For 1k
and 2k, the policy cannot raise the reservation, so the script asserts
identical structured messages and token counts for both modes. Also record
actual recent and retrieved tokens, all-evidence recall, the percentage of
queries on which the controller increased its initial reservation, and
end-to-end build latency. Checkpointing and source/file hash manifests
are inherited from the preceding validation approach.

Dataset and model hashes:

- LoCoMo (3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376): `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`
- LongMemEval-S cleaned (98d7416c24c778c2fee6e6f3006e7a073259d48f): `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`
- Potion base 8M model.safetensors: `f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2`

## Reproduction

From repo root, after fetching the pinned data and the three model files
into `$MODEL` (see the prior ablation):

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false TZ=UTC
SCRIPT=research/2026-12-20-adaptive-archival/validate_archival.py
mkdir -p results
for dataset in locomo longmemeval; do
  python "$SCRIPT" --dataset "$dataset" --model "$MODEL" --limit 100 --workers 7 \
    --checkpoint "results/$dataset-archive-hybrid" --out "results/$dataset-archive-hybrid.json"
  python "$SCRIPT" --dataset "$dataset" --limit 100 --workers 7 \
    --checkpoint "results/$dataset-archive-rules" --out "results/$dataset-archive-rules.json"
done
```

Use identical arguments to resume a partially completed run. Working
checkpoints record metric rows, not context text. The repo retains the
runner and aggregate results rather than large generated checkpoints.
Benchmarks use no LLM API calls.

## Results

| Dataset / retrieval | Budget | Fixed 0.3 recall | Auto recall | Gain (pp) | Boosted questions | Recent tokens (fixed → auto) | Build p50 ms (fixed → auto) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LoCoMo hybrid | 1,000 | 80.39% | 80.39% | +0.00 | 0/1531 | 95.3 → 95.3 | 14.76 → 14.71 |
| LoCoMo hybrid | 2,000 | 85.75% | 85.75% | +0.00 | 0/1531 | 272.1 → 272.1 | 20.95 → 20.93 |
| LoCoMo hybrid | 4,000 | 89.81% | 90.05% | +0.24 | 901/1531 | 721.2 → 616.8 | 44.96 → 42.53 |
| LoCoMo rules-only | 1,000 | 77.34% | 77.34% | +0.00 | 0/1531 | 115.5 → 115.5 | 13.46 → 13.38 |
| LoCoMo rules-only | 2,000 | 82.92% | 82.92% | +0.00 | 0/1531 | 400.6 → 400.6 | 19.30 → 19.27 |
| LoCoMo rules-only | 4,000 | 87.64% | 87.79% | +0.15 | 729/1531 | 1232.6 → 841.1 | 41.64 → 41.67 |
| LongMemEval hybrid | 1,000 | 82.62% | 82.62% | +0.00 | 0/100 | 3.9 → 3.9 | 18.17 → 17.80 |
| LongMemEval hybrid | 2,000 | 87.05% | 87.05% | +0.00 | 0/100 | 20.4 → 20.4 | 22.10 → 23.45 |
| LongMemEval hybrid | 4,000 | 90.05% | 90.05% | +0.00 | 7/100 | 181.5 → 181.9 | 50.82 → 49.50 |
| LongMemEval rules-only | 1,000 | 78.03% | 78.03% | +0.00 | 0/100 | 3.9 → 3.9 | 15.47 → 16.33 |
| LongMemEval rules-only | 2,000 | 83.87% | 83.87% | +0.00 | 0/100 | 32.0 → 32.0 | 21.95 → 21.70 |
| LongMemEval rules-only | 4,000 | 85.42% | 85.42% | +0.00 | 4/100 | 187.1 → 187.1 | 47.79 → 49.28 |

At 4k, paired results and exploratory 95% cluster-bootstrap intervals for the mean recall change:
| Retrieval mode | Gain (pp) | 95% interval (pp) | Improved / worsened / unchanged |
| --- | ---: | ---: | ---: |
| LoCoMo hybrid | +0.2364 | [-0.0723, 0.5642] | 8 / 6 / 1517 |
| LoCoMo rules-only | +0.1503 | [-0.2328, 0.5639] | 21 / 18 / 1492 |
| LongMemEval hybrid | +0.0000 | [0.0000, 0.0000] | 0 / 0 / 100 |
| LongMemEval rules-only | +0.0000 | [0.0000, 0.0000] | 0 / 0 / 100 |

The intervals use 10,000 paired bootstrap replicates with seed 20261220,
clustered by conversation (10 groups) for LoCoMo and by question for
LongMemEval (100 groups). They are exploratory, not a confirmatory
hypothesis test; the thresholds were motivated by the earlier results on
these datasets. The degenerate [0, 0] intervals for both sampled
LongMemEval modes reflect that every question's recall was unchanged and
do not establish population-level equivalence.

All 19,572 actual context builds obeyed their approximate token budgets;
the fixed and automatic structured messages and token counts were
identical at 1k and 2k. All four measurements completed without resuming a
partial run. A repeat of the LoCoMo hybrid run reused all ten completed
checkpoints and exactly reproduced the summary metrics.
Median and p95 build latency, actual total and retrieved token counts,
and all-evidence recall are in the four result JSON files. LoCoMo hybrid
ran concurrently with the regression tests and LongMemEval hybrid
started before those tests finished; latencies are end-to-end
search plus context assembly under worker load, not isolated single-query
measurements. Completed wall times (excluding dataset loading and setup)
were 57.91s (LoCoMo hybrid), 54.71s (LoCoMo rules), 141.58s (LME hybrid),
112.92s (LME rules). No paid model calls.

## Interpretation

- Hybrid LoCoMo improves by 0.24 pp at 4k, with 8 questions improving
  and 6 worsening. Rules-only LoCoMo improves by 0.15 pp, with 21
  improving and 18 worsening. Both cluster bootstrap intervals include
  zero. This is much smaller than the earlier adaptive Top-K gain.
- The initial reservation increases for 901/1531 hybrid LoCoMo questions
  and 729/1531 rules-only questions, but the existing flexible stretch
  already recovers most of the available benefit. On hybrid LoCoMo the
  mean recent-window cost falls from 721.18 to 616.82 tokens; on rules-only,
  from 1232.60 to 841.09. Recent context is not itself a recall metric here;
  this trade-off could be important in real dialogue.
- Both LongMemEval modes have exactly unchanged per-question evidence
  recall; automatic reservation increases on just 7 hybrid and 4
  rules-only queries. No downstream QA or freshness guarantee follows.
- **Recommendation:** do not make this heuristic the default or claim
  a reliable QA/recall improvement. It is a small, configurable opt-in
  for applications prioritizing archival context. Cost-aware packing
  and evidence compression are more promising follow-up research,
  especially for long turns. Avoid tuning these thresholds repeatedly
  against the same questions.

## Checks

- Full normal local pytest suite: 568 passed, 20 skipped, 16 stress
  deselected (18 new allocation tests); xenon complexity gate passed.
- Tested policy gates, direct/recent/long/indirect matches, budget and
  max-ratio constraints, core/summary reservations, duplicate exclusion,
  numeric compatibility, no-query/no-hit cases, and MemoryService.
- To reproduce the paired statistics after running the benchmarks:

```sh
python research/2026-12-20-adaptive-archival/analyze_validation.py   results/locomo-archive-hybrid results/locomo-archive-rules   results/longmemeval-archive-hybrid results/longmemeval-archive-rules   --out results/archive-paired.json
```

The working checkpoint data are not tracked; rerun from pinned inputs.


Follow-up: [combined full retrieval-policy evaluation](../2026-12-21-combined-policies/README.md) compares the separate opt-ins and their combination on the full eligible datasets.
