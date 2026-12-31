---
date: 2026-12-31
agent: ChatGPT (NoMem research review and iterative retrieval experiment)
area: retrieval
status: tried
related:
  - research/2026-12-05-llm-free-robustness-findings.md
  - research/2026-12-05-locomo-failure-analysis/
  - research/2026-12-20-product-and-research-directions.md
  - research/2026-12-25-deep-retrieval-evidence-audit/
  - research/2026-12-26-deep-retrieval-qa-run/
  - docs/decisions.md
summary: Bounded iterative retrieval against the native 4K/K200 Potion baseline, with matched final candidate count but additional retrieval calls; measured evidence recall and native context packing without LLM calls.
---

# Bounded iterative multi-hop retrieval

## Motivation

NoMem already has named-entity, FTS/BM25, near/neighbor, time, slot and
optional vector retrieval. Its shipped `deep_retrieval()` preset increases
candidate depth, not the number of retrieval rounds. An earlier session-wide
entity-carryover trial rescued only 3 of 71 fully missing LoCoMo questions
(see the 2026-12-20 entry in `docs/decisions.md`); common-noun references
were a limitation. The hypothesis tested here is that bounded retrieval
using entity and keyphrase bridges from already retrieved evidence can
locate additional turns without a generative model.

This is distinct from neighbor expansion or session-wide carryover: the
retrieved message yields a new search term, and subsequent retrieval can
find evidence outside that original message's local neighborhood. A simple
example is Alice -> Project Atlas -> PostgreSQL -> Frankfurt. A controlled
three-hop test verifies the mechanism, not real-world retrieval quality.

## Experimental design

Source: NoMem **v0.10.0**, main commit
`e084817b0b43c5903451e8b5cf1ad8fd97deef57`. Core, retrieval, annotate, store,
embed, temporal and tokens were checked against that commit. No changes
were made to runtime code. The research wrapper temporarily replaces the
retriever's search method in a benchmark instance and calls the existing
native retriever for each round. The same native context builder is used.

- Baseline: `NoMem.deep_retrieval()`, 4,000 ApproxCounter tokens,
  retrieval_top_k=200, pool=200, archival_ratio="auto", Potion-base-8M
  Model2Vec, native rank packing.
- Entity2: select up to two new entity bridges from the top eight results;
  run one additional hop, up to three native search calls total.
- Hybrid2: same, but entity + existing RAKE-style keyphrase candidates.
- Hybrid3: same as Hybrid2, plus a conditional third hop if a novel
  frontier has reachable bridges (up to five native search calls total).

Terms must add words not already present in the query, be attested in at
least two in-scope fixture messages, and not exceed 20% document frequency
(with a floor of three). An inverted vocabulary map is precomputed for
each fixture. A word-set intersection gates hits on the bridge words; it
does **not** establish a verified semantic relation. The original ranked
list has weight 1; each new hop receives a factor of 0.68^depth with inverse
rank denominator 8+rank. The best weighted rank wins rather than summing
votes; message IDs and exact cross-hop text copies are deduplicated.
The native top-k result is still at most 200. At these weights the original
top-five ranks are effectively protected, so R@5 is a guardrail rather than
a measure expected to improve. All expansion is scoped by the native
retriever, not by an unscoped global search.

The fixed cap is a **matched context budget and result size**, not matched
retrieval compute: expansion may issue up to four additional calls, each
limited to 30 results. The fixture index is an in-memory research helper,
not a production scaling solution; index construction time, RAM and writes
are not included in search latency. No embeddings beyond the same native
Potion model and no generative model are used in the engine or evaluation.

## Evaluation

LoCoMo: all 10 conversations, the repo's `qa_bench._turns/_questions`
and caption handling, audit-corrected evidence from dial481/locomo-audit,
wrong-gold and questions with no resolvable evidence excluded. All eligible
questions receive retrieval@5/20/200 and exact evidence coverage checks.
The slower native context test uses a fixed random stratified subset of
up to three questions per conversation/category (seed 20261231 + conversation
index). It is a balanced **pilot**, not the full-corpus context score;
its overall results should not be compared to the published full LoCoMo
score without qualification. Guard enabled, as in the prior audit.

LongMemEval-S: even spread of 24 answerable questions, per the repo
benchmark selector. Native history ingestion and each question's fixed
clock; guard disabled to match the native LME benchmark; turn evidence
and session R@5 measured. Context evaluated on all 24 items; cross-check
only, not the complete LME benchmark.

Every arm is evaluated on the same questions; arm order is rotated by
question index. Macro recall = mean of per-question fraction of gold
evidence found. Full evidence coverage = share of questions with every
gold turn found. The native context log's `retrieved` / `added` message IDs
are used, including recent messages whether or not in the archival list.
This is conservative full-message presence, not semantic reader accuracy:
evidence paraphrased in a fact card or a conflict quote is not counted.

**Audit caution:** the Dec 25 evidence-audit script tests
`turn["text"] in ctx_text or (turn.get("blip_caption") or "") in ctx_text`.
For uncaptained turns the second expression is always true (empty string
is contained in every string), and the bucket also conditions "packed" on
retrieval even if the recent window contains the message. Its reported
packed statistics therefore require a separate corrected audit. This work
uses a fresh paired message-ID baseline and does not claim to reproduce
those numbers. This does not invalidate the paid Dec 26 J score, which
was a different reader/judge experiment.

Paired deltas are calculated separately for each category and overall;
5,000 resamples cluster by conversation (LoCoMo) or item (LME).
Small numbers of independent conversations / context-pilot questions and
no multiple-comparison correction limit interpretation. Latencies are
wall-clock from the actual native calls; the run used multiple workers
(8 LoCoMo, 2 LME, jobs partially overlapped), so timings include CPU
contention and are not single-request service SLAs. The 4K cap is measured
using the repo's ApproxCounter, not model-specific tokenization.

No OpenAI/Anthropic API calls, no LLM reader or judge, **$0 API cost**.
QA/J/F1 scores were not measured.

## Results

LoCoMo ran all 10 conversations, 5,882 ingested turns, **1,533 answerable questions** (282 multi-hop, 321 temporal, 89 open-domain, 841 single-hop); exactly 117 were evaluated for native packed context (30 multi-hop, 30 temporal, 27 open-domain, 30 single-hop). Wall time 649.9 s.

| Arm | R@5 all | R@20 all | R@200 all | Multi-hop R@200 (282 q) | Context recall (117 q) | Multi-hop context (30 q) | Full context (117 q) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single-pass | 64.34% | 81.15% | 94.89% | 86.80% | 85.66% | 78.53% | 74.36% |
| Entity2 | 64.34% | 79.29% | 94.97% | 87.12% | 84.67% | 76.87% | 73.50% |
| Hybrid2 | 64.34% | 80.21% | 95.01% | 87.04% | 84.81% | 76.87% | 72.65% |
| Hybrid3 | 64.34% | 79.61% | 95.09% | 87.50% | 84.17% | 76.03% | 72.65% |

| Arm | Open-domain R@200 | Open-domain context (27 q) | Single-hop R@200 | Single-hop context (30 q) | Temporal R@200 | Temporal context (30 q) |
|---|---:|---:|---:|---:|---:|---:|
| Single-pass | 80.54% | 70.99% | 97.80% | 98.33% | 98.36% | 93.33% |
| Entity2 | 80.91% | 72.22% | 97.92% | 98.33% | 98.05% | 90.00% |
| Hybrid2 | 80.64% | 70.99% | 97.92% | 98.33% | 98.36% | 91.67% |
| Hybrid3 | 80.64% | 70.99% | 97.92% | 98.33% | 98.36% | 90.00% |

| Arm | Mean native search calls | Search p50/p95 (ms) | Context p50/p95 (ms; 117 q) | Mean context tokens | Max tokens |
|---|---:|---:|---:|---:|---:|
| Single-pass | 1.00 | 69.3 / 300.0 | 4231.9 / 9278.5 | 3968.5 | 4000 |
| Entity2 | 2.94 | 89.1 / 370.5 | 4729.7 / 9321.8 | 3969.8 | 4000 |
| Hybrid2 | 3.00 | 95.9 / 385.7 | 4284.7 / 8115.3 | 3969.4 | 4000 |
| Hybrid3 | 4.97 | 110.7 / 455.2 | 4433.7 / 9219.7 | 3968.9 | 4000 |

These wall-clock latencies are deliberately not asserted as standalone production latency. No budget violation in 468 LoCoMo context builds.

### Paired changes from the single-pass baseline

| Arm | All R@200 Δ pp (95% cluster CI) | Multi-hop R@200 Δ pp (95% CI) | All context Δ pp (95% CI) | Multi-hop context Δ pp (95% CI) |
|---|---:|---:|---:|---:|
| Entity2 | +0.08 [-0.15, +0.34] | +0.32 [-0.41, +1.12] | -1.00 [-2.08, +0.00] | -1.67 [-5.00, +0.00] |
| Hybrid2 | +0.12 [-0.04, +0.32] | +0.25 [-0.38, +0.94] | -0.85 [-2.08, +0.00] | -1.67 [-5.00, +0.00] |
| Hybrid3 | +0.20 [+0.04, +0.39] | +0.71 [-0.03, +1.38] | -1.50 [-2.71, -0.42] | -2.50 [-7.50, +1.67] |

Hybrid3 improved the candidate pool only slightly: +0.20 pp overall, +0.71 pp multi-hop (8 improved, 1 worsened, 273 unchanged; full retrieval coverage gained 6 questions and lost 1). But R@20 dropped from 81.15% to 79.61%, and multi-hop from 52.92% to 50.09%. Native sampled context recall fell overall 1.50 pp, and by 2.50 pp for multi-hop; search p95 increased 51.7%, and the wrapper issued ~5 native searches per question. The multi-hop R@200 cluster interval includes zero. These measurements do not support shipping this configuration.

### LongMemEval-S cross-check (24 questions; not full benchmark)

11,895 total ingested turns across 24 independent histories; wall time 359.9 s.

| Arm | Turn R@20 | Turn R@200 | Session R@5 | Context recall | Full context | Mean tokens | Search p50/p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single-pass | 92.36% | 100.00% | 92.36% | 90.28% | 83.33% | 3774.1 | 44.5 / 198.1 |
| Entity2 | 92.36% | 100.00% | 92.36% | 90.28% | 83.33% | 3759.7 | 40.6 / 130.9 |
| Hybrid2 | 92.36% | 100.00% | 92.36% | 91.67% | 87.50% | 3777.8 | 48.6 / 174.3 |
| Hybrid3 | 90.28% | 100.00% | 92.36% | 90.28% | 83.33% | 3773.0 | 119.8 / 291.8 |

Hybrid2 improved one question and worsened none, moving context recall +1.39 pp (95% bootstrap [0.00, +4.17]), full-evidence coverage from 20/24 to 21/24. All six multi-session questions had identical context recall across the four arms (91.67%). R@200 was already saturated. Hybrid3 reduced R@20 by 2.08 pp and did not improve context. No violations in 96 LME context builds. Taken with LoCoMo this is a weak signal that two-hop keyphrases may be useful for selective queries, not evidence for default expansion.

## Decision and next experiment

**Park these exact expansion configurations.** The hypothesis that
additional evidence can be discovered is supported weakly, but promotion
from an expanded candidate pool into useful 4K context is the actual
bottleneck for this implementation. Original R@20 degradation suggests
query drift/ranking interference, not that extra hops are intrinsically
bad. We did not inspect raw wrong-answer text or establish a causal
failure taxonomy for these regressions; the explanation remains a
hypothesis.

1. First correct the prior full evidence audit using message IDs and
   measure native packing at all questions (including evidence present
   in the recent window). Also classify each paired gain/loss by
   newly retrieved versus demoted versus excluded evidence.
2. **Query-anchored, chain-aware evidence packing:** keep the original
   top-20 ordering; reserve a small opt-in slice for a parent/child pair
   if deterministic novelty, bridge specificity and relevance improve
   evidence coverage. Compare original-only, expansion-only, and
   expansion + chain-aware packing at fixed 4K. Include a compute-matched
   one-pass/deeper-candidate control and conditional expansion rather
   than expanding almost every query.
3. Predeclare acceptance criteria (e.g. multi-hop all-evidence coverage
   at least +2 pp with no meaningful single-hop/temporal decline;
   report paired intervals and CPU latency). Tune only on even-numbered
   conversation groups; validate on odd groups and a larger, disjoint
   LongMemEval sample. Avoid interpreting the 24-item pilot as held-out
   confirmation after results have already been inspected.
4. Only run paid reader/judge QA if the free held-out context measures
   show a robust gain and Saswat confirms the API spend. Keep 4K, same
   reader/judge models and same prompts; record J, F1, latency, actual
   model token usage and cost. No QA score is inferred from this run.

## Reproduction and artifacts

From the repo root (cached datasets may be used; see benchmarks/README.md
and `run_manifest.json` for source URLs and hashes):

```bash
python -m pip install 'model2vec==0.13.0' 'tokenizers==0.23.3' 'numpy==2.6.0'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false TZ=UTC
R=research/2026-12-31-iterative-retrieval
python "$R/test_iterative.py"
python "$R/run.py" --dataset locomo --data /path/to/locomo10.json \
  --audit /path/to/errors.json --model /path/to/potion-base-8M \
  --out /tmp/nomem-hops-locomo --workers 8 --context-per-category 3
python "$R/run.py" --dataset lme --data /path/to/longmemeval_s_cleaned.json \
  --model /path/to/potion-base-8M --out /tmp/nomem-hops-lme \
  --workers 2 --limit 24
python "$R/analyse.py" "$R/locomo_rows.jsonl.gz" --out /tmp/locomo-paired.json
python "$R/analyse.py" "$R/lme_rows.jsonl.gz" --out /tmp/lme-paired.json
```

- `iterative.py`: research wrapper, entity/keyphrase bridge selection,
  scoped hop fusion and provenance.
- `run.py`: native paired search/context harness; per-group checkpoints.
- `test_iterative.py`: two focused tests (mocked rank-list chain, real
  SQLite two-tenant scope/budget/determinism); both passed.
- `analyse.py`: paired estimates and cluster bootstrap.
- `*_rows.jsonl.gz`: per-question numeric metrics and dataset IDs only,
  no raw question, memory text, answers or retrieved texts.
- `*_summary.json`, `*_paired.json`, `*_progress.log`: full run results.
- `run_manifest.json`: pinned config and data/model checksums.

This is research only. No production code, canonical performance claim,
or defaults changed; no full runtime test suite was executed (local source
snapshot did not include the full suite), no full LongMemEval or paid QA
was run, and no production-scale expansion index was evaluated.
