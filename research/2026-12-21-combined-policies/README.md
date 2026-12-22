---
date: 2026-12-21
agent: ChatGPT (NoMem research and implementation conversation)
area: benchmarks
status: tried
related:
  - research/2026-12-20-retrieval-ablation/README.md
  - research/2026-12-20-adaptive-archival/README.md
  - research/2026-12-21-cost-aware-packing/README.md
  - PR #70
  - PR #71
  - PR #72
summary: Full native evidence-recall benchmark of original fixed Top-K and the adaptive Top-K, archival-allocation and cost-packing policies separately and combined.
---

# Combined retrieval-policy benchmark

**Completed:** both full eligible datasets in hybrid and rules-only modes;
60,030 native context builds, zero ApproxCounter budget overruns.

## Research question

Previous opt-in features were evaluated separately: adaptive Top-K (PR #70),
adaptive archival allocation (PR #71) and cost-aware packing (PR #72).
Cost-aware packing improved LongMemEval-S on 100 development questions and
50 disjoint holdout questions, while LoCoMo had small regressions. This
experiment evaluates every eligible evidence-labelled question and holds
the source code, datasets and other settings constant.

Use the actual code from merged main
`1a86d17e7ead1126d4a74ab0815fcd5ca71bc8fc` (tree
`26f7d0f314cc2f9c92b57a5d3f479321e31b940c`). No production change.

### Policies

| Label | Retrieval Top-K | Initial archival ratio | Packing |
| --- | --- | --- | --- |
| legacy | 30 | 0.3 | rank |
| adaptive_k | auto | 0.3 | rank |
| adaptive_k_archive | auto | auto | rank |
| adaptive_k_cost | auto | 0.3 | cost |
| combined | auto | auto | cost |

All have `archival_max_ratio=0.9`, the same default fact, summary, date,
conflict and guard settings, no reranker, and the same active token counter.
Adaptive Top-K resolves to 30/50/100 at budgets 1k/2k/4k. Allocation
uses the original relevance-ranked hits; the cost-aware packer only
changes the selection order. The four auto-K arms form a 2×2 factorial for
allocation and packing; the fifth is the original fixed-K control.
This is not a full three-factor factorial (the K30 cost/auto-allocation
arms are not measured).

Each policy calls the native `build_context` and actual search independently.
No reused hits, no cached assembly. Policy order rotates across questions.
Use one in-memory SQLite history per conversation in LoCoMo or per question
in LongMemEval, ingested separately for hybrid and rules-only retrieval
since embedding can influence write-time conflict detection.

### Datasets and metric

- LoCoMo: 10 conversations, 1,531 eligible questions from categories 1–4
  with resolvable gold turn evidence; include image captions as in the
  canonical repo retrieval harness.
- LongMemEval-S cleaned: **all 470 answerable questions** with gold turns;
  30 abstention questions excluded from evidence recall because they
  lack relevant answer evidence. The 470 histories contain 231,606 turns.
  Measure the 320 not present in the earlier 100+50 sample separately.
- Context evidence recall: mean per-question fraction of distinct gold
  message IDs whose full original or date-resolved text is in the
  assembled context, consistent with previous native tests. All-evidence
  recall: fraction of questions with every labelled evidence turn found.
- Search recall @5, @10 and the configured K: mean fraction of gold
  message IDs found in the first 5/10/K positions of the actual context
  candidate list, not a separate direct search call. The two packing
  strategies and both allocation policies must have identical raw ranking
  at a given auto K. This measures retrieval, not answer accuracy.
- Record p50/p95 combined native search+assembly latency, search p50,
  average recent/retrieved/total counted tokens, number of expanded
  archival reservations, and per-question changes. All counted budgets
  use ApproxCounter and are approximate relative to provider tokenizers.
- Every context is checked for the hard counter-based budget, an independent
  recount, and non-overlapping recent/retrieved log IDs. At 1k/2k,
  automatic allocation must yield identical messages to fixed allocation
  holding packing constant. At 1k the legacy and auto-K rank contexts
  must match exactly. Every build must call search once.
- Paired 10,000-replicate bootstrap over conversations (LoCoMo) or
  questions (LongMemEval), seed 20261221. Intervals are exploratory,
  unadjusted for multiple comparisons. The allocation × packing interaction
  is (combined − cost-only) − (archive-only − auto-K rank), in pp.
- Machine: 9 vCPUs AMD EPYC 9V74, ~9.7 GiB RAM, eight worker processes,
  Python 3.12.16, SQLite 3.55.0, NumPy 2.3.5, Model2Vec 0.13.0, UTC.
  Timings include instrumentation and concurrent load, not ingestion,
  and are not production service latency guarantees.

### Pinned inputs

- LoCoMo `3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376`, SHA-256
  `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`.
- LongMemEval-S cleaned `98d7416c24c778c2fee6e6f3006e7a073259d48f`,
  SHA-256 `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`.
- minishlab/potion-base-8M model.safetensors SHA-256
  `f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2`.
- Complete source and config/tokenizer/model fingerprints in the result
  manifests; no online model inference and no paid generation/judge calls.

## Reproduction

Use the merged source above (or this research branch with unchanged
production code), fetch the pinned data and persist the local model files
as described in the prior experiments.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false TZ=UTC
DIR=research/2026-12-21-combined-policies
mkdir -p results
for dataset in locomo longmemeval; do
  python "$DIR/validate_combined.py" --dataset "$dataset" --limit 0 --workers 8 \
    --model "$MODEL" --checkpoint "results/$dataset-hybrid" \
    --out "results/$dataset-hybrid.json"
  python "$DIR/validate_combined.py" --dataset "$dataset" --limit 0 --workers 8 \
    --checkpoint "results/$dataset-rules" --out "results/$dataset-rules.json"
done
for name in locomo-hybrid locomo-rules longmemeval-hybrid longmemeval-rules; do
  python "$DIR/analyze_combined.py" "results/$name" --out "results/$name-analysis.json"
done
```

Each conversation/question checkpoint is atomically written, with a manifest
guarding input/model/source hashes and parameters; rerun with identical
arguments to resume. Only aggregate results, sampling metadata from earlier
runs and scripts are tracked in Git, not raw dialogue or bulky working
checkpoints. No LLM QA accuracy claims.

## LoCoMo results (full eligible set, 1,531 questions)

### locomo-hybrid

| Policy | 1k evidence recall | 2k | 4k | 4k all evidence | 4k candidate recall@K | 4k build p50 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| legacy | 80.39% | 84.11% | 85.48% | 78.64% | 83.70% | 16.88 |
| adaptive_k | 80.39% | 85.75% | 89.81% | 83.41% | 90.33% | 45.31 |
| adaptive_k_archive | 80.39% | 85.75% | 90.05% | 83.47% | 90.33% | 42.94 |
| adaptive_k_cost | 79.55% | 85.55% | 89.62% | 83.15% | 90.33% | 46.28 |
| combined | 79.55% | 85.55% | 89.69% | 83.21% | 90.33% | 43.12 |

### locomo-rules

| Policy | 1k evidence recall | 2k | 4k | 4k all evidence | 4k candidate recall@K | 4k build p50 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| legacy | 77.33% | 81.16% | 82.95% | 77.01% | 81.37% | 15.26 |
| adaptive_k | 77.33% | 82.92% | 87.64% | 82.04% | 89.30% | 40.30 |
| adaptive_k_archive | 77.33% | 82.92% | 87.79% | 82.23% | 89.30% | 40.61 |
| adaptive_k_cost | 76.72% | 83.13% | 87.61% | 81.78% | 89.30% | 40.99 |
| combined | 76.72% | 83.13% | 87.89% | 82.17% | 89.30% | 41.30 |

At 4k, hybrid combined versus legacy: +4.21 pp, paired 95% interval
[+3.53,+4.98], 150 improved / 22 worsened / 1,359 unchanged. Hybrid
allocation without cost packing is better overall (90.05% versus 89.69%);
combined vs allocation-only is -0.36 pp [-0.64,-0.13]. Combining does not
add the independent effects. Rules-only combined versus legacy: +4.93 pp
[+3.69,+6.24], 151 improved / 24 worsened / 1,356 unchanged. Combined
beats allocation-only by +0.09 pp [-0.10,+0.29], an uncertain difference.
At 1k cost-aware packing regresses in both retrieval modes.

All 45,930 context builds across the two LoCoMo runs fit their budgets.
For all 36,744 comparisons of the previously measured standalone policy
rows (archive and cost validations, both retrieval modes, with the
shared adaptive-K baseline counted twice), the per-question evidence
recall, all-evidence flag, total/recent/retrieved tokens match the prior
saved rows exactly. These are metric comparisons, not identical text
assertions across separate experiments.

At 4k hybrid, combined multi-hop recall 72.34% versus legacy 60.31%
(n=281), open-domain 64.20% versus 52.83% (n=89), single-hop 96.35%
versus 94.93% (n=841), temporal 94.51% versus 91.82% (n=320). Harder
multi-hop/open-domain categories gain most from the deeper candidate pool.
Per-category detailed results in the analysis JSON.

## LongMemEval-S results (full 470 answerable questions)

### longmemeval-hybrid

| Policy | 1k evidence recall | 2k | 4k | 4k all evidence | 4k candidate recall@K | 4k build p50 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| legacy | 83.57% | 89.08% | 92.22% | 87.02% | 94.33% | 15.92 |
| adaptive_k | 83.57% | 88.98% | 92.43% | 87.45% | 98.69% | 45.57 |
| adaptive_k_archive | 83.57% | 88.98% | 92.43% | 87.45% | 98.69% | 45.16 |
| adaptive_k_cost | 86.59% | 91.18% | 96.28% | 92.98% | 98.69% | 49.66 |
| combined | 86.59% | 91.18% | 96.28% | 92.98% | 98.69% | 49.80 |

At 4k, combined versus legacy: +4.06 pp, paired 95% interval [+2.69,+5.56],
37 improved / 0 worsened / 433 unchanged. All-evidence recall rises from
87.02% to 92.98%. The combined mean context length is 3,775.52 counted
tokens versus 3,773.84 for legacy. Candidate recall@K rises from 94.33%
(K30) to 98.69% (K100); cost packing improves the selection of those
same candidates. The cost-only arm at adaptive K recovers 96.28%, identical
evidence recall to combined on every question. Automatic allocation raises
the 4k initial reservation on 36 histories but does not alter recall for
either packing strategy; the 4k interaction is exactly zero on this set.
Cost packing vs adaptive-K rank is +3.84 pp [+2.49,+5.34], 35 improved,
0 worsened, 435 unchanged.

The 320 answerable questions not in the earlier primary and holdout samples
provide a more useful generalization check: legacy 92.46%, adaptive K
92.62%, both cost-aware arms 96.18%; combined vs legacy +3.72 pp
[+2.16,+5.47] (25 improved, 0 worsened), cost vs adaptive-K rank +3.56 pp
[+2.04,+5.29] (24 improved, 0 worsened). These are not independent of the
full-set average; they are a disjoint split of that average. Previous
sample scores are reproduced on their corresponding subgroups.

At 1k the combined mode gains +3.02 pp over legacy, without increasing K.
At 2k the K50 rank arm slightly underperforms K30 on this dataset
(88.98% vs 89.08%), while cost packing improves to 91.18%. Deeper retrieval
alone is not a guaranteed context recall improvement because the working
window and archival packing compete for tokens.

All 1,300 comparisons to the saved standalone LongMemEval hybrid metric
rows (600 archive validation, 600 cost validation, 100 holdout validation)
match exactly on recall, all-evidence flag, total/recent/retrieved tokens.
The full-run source is the joined implementation, so this checks the
merge did not change either standalone policy's measured behavior.

### longmemeval-rules

| Policy | 1k evidence recall | 2k | 4k | 4k all evidence | 4k candidate recall@K | 4k build p50 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| legacy | 77.33% | 84.67% | 86.94% | 80.21% | 89.47% | 15.59 |
| adaptive_k | 77.33% | 84.79% | 87.49% | 81.06% | 93.79% | 42.89 |
| adaptive_k_archive | 77.33% | 84.79% | 87.49% | 81.06% | 93.79% | 41.91 |
| adaptive_k_cost | 79.96% | 86.41% | 89.23% | 82.98% | 93.79% | 46.47 |
| combined | 79.96% | 86.41% | 89.23% | 82.98% | 93.79% | 46.54 |

At 4k, combined versus legacy: +2.29 pp, paired 95% interval [+1.38,+3.34],
26 improved / 0 worsened / 444 unchanged. All-evidence recall increases
80.21% to 82.98%. At fixed adaptive K, cost-aware packing improves recall
by +1.74 pp [+0.93,+2.66] (21 improved, 1 worsened, 448 unchanged).
Automatic allocation expands the reservation for 29 of the 470 histories
but makes no recall difference for either packing strategy. The 4k
allocation × packing interaction is zero. On the 320 previously unsampled
histories, combined vs legacy +1.86 pp [+0.94,+2.93] (16 improved,
0 worsened). Both 600-row saved standalone rules-only validation
comparisons (allocation and cost packing) match on recall, all-evidence
flag, total/recent/retrieved tokens across the original 100 questions.

## Comparison at 4k: original vs all opt-ins

| Dataset / retrieval | Legacy recall | Combined recall | Gain (pp) | Combined all evidence | Candidate recall @100 | Build median ms legacy → combined | Recent tokens legacy → combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LoCoMo hybrid | 85.48% | 89.69% | +4.21 | 83.21% | 90.33% | 16.88 → 43.12 | 2792.38 → 627.36 |
| LoCoMo rules | 82.95% | 87.89% | +4.93 | 82.17% | 89.30% | 15.26 → 41.30 | 2776.14 → 850.93 |
| LongMemEval hybrid | 92.22% | 96.28% | +4.06 | 92.98% | 98.69% | 15.92 → 49.80 | 277.79 → 195.33 |
| LongMemEval rules | 86.94% | 89.23% | +2.29 | 82.98% | 93.79% | 15.59 → 46.54 | 264.93 → 201.63 |

The cost of higher recall is increased retrieval/build time and displacement
of recent turns, especially on LoCoMo. These are measured concurrent
latencies, not single-query production latency. At 4k, compared instead
with adaptive-K rank (same K100), LongMemEval hybrid cost/combined p50 is
49.66/49.80 ms versus 45.57 ms rank. No additional LLM or embedding
inference beyond the existing retrieval model is introduced.

## Conclusion

- 60,030 contexts evaluated (2,001 eligible questions × five policies ×
  three budgets × two retrieval modes). All fit their counter-based
  budgets. Actual context recounts agree, no duplicated recent/archival
  message IDs in the log, identical ranking across the four same-K arms,
  and identical structured contexts for the automatic-allocation equivalence checks
  at small budgets. The runs took about 1,132 seconds (18.9 minutes)
  combined, excluding setup/analysis.
- Hybrid 4k full answerable LongMemEval-S: **96.28% context recall** and
  92.98% all-evidence recall, 98.69% turn candidate recall@100. This is a
  full answerable-set result, not QA accuracy (30 abstentions excluded).
  The prior 96.48% combined 150-question score was a sample.
- LoCoMo hybrid best overall tested: **90.05% context recall** with adaptive
  Top-K + adaptive allocation and rank packing. All three gives 89.69%;
  no universal preset. Rules-only combined is highest at 4k (87.89%),
  but its difference vs allocation alone is not persuasive.
- For long heterogeneous histories, adaptive-K + cost packing with ordinary
  numeric archival allocation is the parsimonious choice on this data:
  allocation does not improve LongMemEval recall. For compact dialogues
  use adaptive-K + rank (optionally adaptive allocation), especially at
  1k where cost packing regresses.
- Keep strategies independently opt-in; do not choose a policy by
  benchmark name in production. A next experiment should pre-register a
  candidate-length profile gate and evaluate on genuinely independent
  histories. Full LongMemEval-S is now observed, so it is no longer a
  held-out tuning test for a new strategy.
- Evidence substring recall may include quoted conflicting evidence
  and does not show that the answer can be produced from it. No downstream
  QA, abstention accuracy, exact provider token cost, or production
  latency/cost savings are established. The next accuracy benchmark
  should use a fixed reader and independent judge with both answerable
  and abstention examples; no paid LLM calls were made here.
- No production code or defaults changed; all results, scripts and
  manifests are research-only. The source had passed 590 tests after
  PR #72 conflict resolution; these benchmark-specific invariants were
  checked throughout the full run.
