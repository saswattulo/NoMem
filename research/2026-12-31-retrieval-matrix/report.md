# NoMem research review — 31 December 2026

**Research-only.** Original local report prepared before the research PR; no production changes.

## Executive decision

28 distinct retrieval configurations (including a baseline, random control and gold-aware diagnostic), 7,734 paired/audit context builds with zero observed budget overruns, and synthetic structured/multilingual probes. No paid reader or judge calls; $0 API cost. Do not ship any new retrieval policy based on these results. The strongest engineering next steps are event-time history indexing and native render-line memoization, followed by a more targeted evidence-chain failure analysis.

## Scope and methodology

NoMem v0.10.0 at e084817b0b43c5903451e8b5cf1ad8fd97deef57. Potion-base-8M (Model2Vec 0.13.0), ApproxCounter, 4K/K200/auto archival base, rank packing, same native NoMem context builder. Fixed 2K and adaptive 2K/4K are intentional budget exceptions. LoCoMo guard enabled; LongMemEval guard disabled to match its native harness. Native contexts used per-call rendered-line memoization to accelerate evidence evaluations; candidate retrieval results shared across arms; this is not a standalone native latency measurement.

The full LoCoMo baseline covered 1,533 answerable questions. Primary paired matrix: 117 stratified questions previously selected in PR #100. Additional validation: 227 different answerable questions, stratified by category/conversation independently of those 117; same conversations, not independent dataset hold-out. LongMemEval-S: 40 answerable items disjoint from the prior 24-item pilot; not full 470. Experimental settings were selected in stages, so confidence intervals are exploratory (3,000 paired cluster-bootstrap draws; 10 conversations or LME item clusters; no multiple-testing correction). All metrics are full-turn evidence recall, not semantic answer/QA accuracy.

## Corrected full LoCoMo audit

Macro recall means average per-question fraction of evidence turns retrieved/packed. All-evidence coverage means fraction of questions with every evidence message packed. Pooled recall weights each evidence turn equally. The previous Dec 25 audit could count empty captions as present; current measurement counts actual native context log message IDs, including working and archived messages. Does not count evidence paraphrased in a state card or embedded in a conflict quote. All 1,533 R@200/R@20 evidence counts and all 117 prior native sampled context counts and token counts reproduced exactly.

| Category | N | R@200 | Macro context recall | All evidence packed | Pooled context recall |
|---|---:|---:|---:|---:|---:|
| all | 1533 | 94.89% | 90.62% | 84.28% | 83.84% |
| multi-hop | 282 | 86.80% | 76.05% | 50.71% | 73.49% |
| open-domain | 89 | 80.54% | 67.21% | 53.93% | 57.92% |
| single-hop | 841 | 97.80% | 95.98% | 95.24% | 95.52% |
| temporal | 321 | 98.36% | 95.87% | 93.46% | 93.92% |

## Stage 1 — paired 117-question LoCoMo and disjoint 40-question LongMemEval matrix

| Arm | LoCoMo context | LoCoMo multi-hop | LoCoMo R@200 | Mean LoCoMo tokens | LME context | LME multi-session | Mean search calls (LoCoMo) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 85.66% | 78.53% | 92.24% | 3968 | 97.50% | 90.91% | 1.00 |
| Pool 400 | 86.73% | 81.03% | 93.26% | 3969 | 97.50% | 90.91% | 1.00 |
| Rules only | 81.32% | 68.25% | 86.70% | 3968 | 90.83% | 80.30% | 1.00 |
| Unanchored bridge union | 84.81% | 76.87% | 92.24% | 3969 | 96.88% | 88.64% | 3.00 |
| Query-anchored bridge union | 85.66% | 78.53% | 92.24% | 3970 | 96.88% | 88.64% | 3.00 |
| Recursive chain rank order | 84.81% | 75.20% | 92.24% | 3969 | 96.88% | 88.64% | 4.68 |
| Chain-aware packing | 85.24% | 76.87% | 92.24% | 3969 | 96.88% | 88.64% | 3.00 |
| Selective chain | 85.24% | 76.87% | 92.24% | 3969 | 96.88% | 88.64% | 2.13 |
| Cost-aware chain | 85.24% | 76.87% | 92.24% | 3969 | 96.88% | 88.64% | 3.00 |
| Candidate novelty | 85.66% | 78.53% | 92.24% | 3968 | 97.50% | 90.91% | 1.00 |
| Random promotion control | 85.66% | 78.53% | 92.24% | 3970 | 98.12% | 93.18% | 1.00 |
| Native cost-aware packing | 83.26% | 74.17% | 92.24% | 3971 | 98.75% | 95.45% | 1.00 |
| History-anchored temporal clock | 86.52% | 78.53% | 92.24% | 3968 | 97.50% | 90.91% | 1.00 |
| Temporal-aware packing | 86.52% | 78.53% | 92.24% | 3969 | 97.50% | 90.91% | 1.00 |
| Conditional temporal labels | 85.66% | 78.53% | 92.24% | 3969 | 97.50% | 90.91% | 1.00 |
| Global recency decay | 81.77% | 71.69% | 92.24% | 3973 | 97.50% | 90.91% | 1.00 |
| Query-gated decay | 85.66% | 78.53% | 92.24% | 3969 | 97.50% | 90.91% | 1.00 |
| Fixed 2K budget | 79.10% | 64.60% | 92.24% | 1971 | 94.38% | 88.64% | 1.00 |
| Adaptive 2K / 4K | 85.02% | 76.03% | 92.24% | 3798 | 97.50% | 90.91% | 1.00 |
| Gold-aware oracle (diagnostic) | 100.00% | 100.00% | 100.00% | 3969 | 100.00% | 100.00% | 1.00 |

Oracle inserts gold evidence explicitly and is only a diagnostic, never deployable. It achieves 100% context recall in these samples: right evidence can fit in 4K for these particular questions, but an oracle is not a retriever. Chain prioritization is a soft priority allotment, not atomic parent-child packing. More native calls/candidates do not imply better evidence placement.

## Stage 2 — 227-question disjoint LoCoMo validation

| Arm | Context recall | Delta (pp) | 95% clustered CI (pp) | Multi-hop context | R@200 | Mean tokens |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 85.99% | +0.00 | [+0.00, +0.00] | 82.86% | 92.38% | 3969 |
| Pool 100 | 85.30% | -0.69 | [-2.62, +0.81] | 83.19% | 90.29% | 3968 |
| Pool 300 | 85.51% | -0.48 | [-1.54, +0.74] | 82.86% | 93.20% | 3969 |
| Pool 400 | 85.18% | -0.81 | [-2.41, +0.65] | 82.86% | 93.34% | 3969 |
| Pool 600 | 85.07% | -0.92 | [-2.55, +0.56] | 82.86% | 93.45% | 3969 |
| Selective pool 400 | 85.73% | -0.26 | [-1.06, +0.79] | 82.86% | 93.30% | 3969 |
| History-anchored temporal clock | 85.99% | +0.00 | [+0.00, +0.00] | 82.86% | 92.38% | 3969 |
| Temporal-aware packing | 86.21% | +0.22 | [+0.00, +0.67] | 82.86% | 92.38% | 3969 |
| Temporal clock + packing | 86.21% | +0.22 | [+0.00, +0.67] | 82.86% | 92.38% | 3969 |
| Pool 400 + temporal packing | 85.62% | -0.37 | [-1.42, +0.81] | 82.86% | 93.34% | 3969 |
| Adaptive 2K / 4K | 85.03% | -0.95 | [-2.60, +0.00] | 82.02% | 92.38% | 3819 |
| Original-query decomposition | 85.25% | -0.73 | [-1.75, +0.10] | 81.89% | 92.37% | 3969 |
| Uncovered-query-term packing | 85.99% | +0.00 | [+0.00, +0.00] | 82.86% | 92.38% | 3969 |
| Native cost-aware packing | 83.13% | -2.86 | [-5.26, -1.14] | 77.58% | 92.38% | 3969 |

### Interpretation

- Pool 400 was +1.07 pp context in the pilot but -0.81 pp on the disjoint validation questions. Pools 300/600 similarly increase candidate recall but decrease context recall. Selective depth is not a reliable fix.

- Chain and anchored retrieval variants fail to generate net context gain. No extra retrieval calls should be the default. Novelty and query-coverage packing are neutral. Query decomposition harms context recall.

- Temporal-aware packing is +0.85 pp in the pilot and +0.22 pp (one newly fully covered question, no lost fully covered question) on validation, neutral on the saturated LME sample. This is a weak signal, not sufficient for shipment.

- Native cost-aware packing helps LongMemEval here (+1.25 pp, consistent with prior research) but hurts LoCoMo (-2.40 pp in pilot, -2.86 pp validation). Keep it opt-in.

- Global recency decay reduces LoCoMo recall by 3.89 pp; query-gated decay is neutral in these samples. Do not infer a general memory-decay benefit.

- Fixed 2K cuts tokens approximately in half but drops pilot context recall 6.56 pp and the LME sample 3.12 pp. Adaptive gating saves only 4.31% of tokens in the LoCoMo pilot with a 0.64-point loss; a cost-matched random allocation of 10/117 questions to 2K achieves expected 85.11% versus 85.02% adaptive. On validation it saves 3.79% tokens, loses 0.95 pp. The oracle budget choice reaches the same pilot context recall while using 2,228 tokens on average, demonstrating potential but not achievable by known policy.

- Rules-only retrieval loses 4.35 pp in LoCoMo pilot and 6.67 pp LME versus Potion; retain hybrid embeddings when available.

## Historical fact handling and temporal reasoning

Synthetic tests are handcrafted; design cases motivated the prototype, newly authored cases are small and not independent external validation. Current fact lookup is not intended to answer historical queries; this is a diagnostic comparison.

| Approach | 29 design point-in-time questions | 15 new questions |
|---|---:|---:|
| Current-only fact lookup | 14/29 | 8/15 |
| Native history interval lookup | 26/29 | 12/15 |
| Ordered event replay | 28/29 | 14/15 |
| Event replay + narrow location normalization | 29/29 | 15/15 |

Three interval errors: same-value late-arriving observation discarded by write-time slot dedupe; trailing temporal marker in location ("Pune again") treated as part of value; late-arriving negation did not close the historical interval. A full replay is expensive (not a production query-time approach). Build an indexed event observation log that retains repeated assertions and negations, event-time validity distinct from transaction time, and explicit ambiguity handling. Do not delete conflicting raw evidence.

Event-relative anchor prototype: native 10/20 (all 10 ambiguous negatives abstained; none of the 10 explicit adjacent anchors resolved), conservative anchored-day rules 20/20 (10 correct resolutions, 10 abstentions). Rules are tightly scoped to single explicit adjacent date, same scope, subject continuity, bounded day/week offset. Not generalized to arbitrary event-relative expressions.

Contradiction probes: 12/12 handcrafted competing personal facts flagged; 0/12 negative/control flags. This does not establish broad contradiction accuracy; no hidden or real domain evaluation.

## Multilingual synthetic retrieval

7 languages: English, Spanish, Hindi, Odia, German, Mandarin, Arabic. Small same-language fact/distractor fixture, 21 direct questions, 21 paraphrase questions, 18 English-to-non-English queries per arm. Shared names sometimes enable lexical matching; differently scripted names do not. Not a multilingual benchmark or universal quality claim.

| Retrieval | Same-language R@1 | Paraphrase R@1 | Cross-lingual R@1 | Cross-lingual R@5 |
|---|---:|---:|---:|---:|
| Rules | 16/21 | 7/21 | 2/18 | 6/18 |
| Hashing | 17/21 | 7/21 | 2/18 | 7/18 |
| Potion | 14/21 | 7/21 | 3/18 | 12/18 |

All three got 21/21 R@5 on same-language and paraphrase prompts in the tiny fixture; that high result is not representative of production. Need multilingual embeddings, real multilingual evidence benchmarks, code-switch tests and language-specific annotation evaluation. No generative fallback or multilingual encoder download was tested.

## Native performance spot check

Separate 12 paired LoCoMo questions in one benchmark process; no rendered-line caching. Partially overlapped tail of validation jobs, small sample, not a service SLA. End-to-end context build times include native retrieval/packing.

| Arm | P50 ms | P95 ms |
|---|---:|---:|
| Baseline | 1556.0 | 1941.2 |
| Pool 400 | 1907.1 | 2956.9 |
| Temporal-aware packing | 1778.9 | 2492.8 |
| Adaptive 2K / 4K | 1764.2 | 2378.4 |

Caching identical archival line rendering within a single context build gave mean 1.507 s native vs 0.098 s cached on 12 test questions (~15.45×), with identical context text, structured messages, token count, and log. An additional 16 synthetic exact parity checks across guard, conflict, date-label, and budget combinations passed. The earlier 117-question native ID-based context results reproduced exactly. This is a research-only engineering opportunity; must implement safely in runtime (bounded per-build cache with correct keys), run full suite and realistic concurrent/load tests before shipping.

## Ranked next tests

1. **Event-time history and out-of-order writes.** Preserve immutable observations for assertions, repeated mentions and negations, separate effective time from transaction time, and query as-of with explicit provenance/warnings. Validate on larger unseen knowledge-update and temporal cases; do not deploy full history replay per query.

2. **Native render-line memoization.** Strong speed signal with exact output parity; validate full unit/property/guard/contradiction suite, single-user and multi-tenant load, CPU/memory, then narrow separate implementation PR.

3. **Evidence-chain failure analysis before more retrieval sweeps.** For missing gold evidence, distinguish never retrieved, retrieved but demoted, retrieved but dropped, and reader/judge failure. Try relation-aware/conditional expansion and group packing only with new held-out evidence; keep baseline rank.

4. **Temporal-aware packing**, small +0.22 pp validation gain, neutral LME. Validate on full temporal questions with more robust timing before making any default change.

5. **Domain/language calibration:** multilingual static embeddings and real cross-lingual benchmarks, fixture-agnostic annotation, guardrail and budget parity.

6. **Paid QA:** only after robust free evidence gains and explicit spend approval; use identical reader/judge prompts and measure actual QA/J/F1, tokens, cost.

## Limitations and decisions

This is a finite, broad offline matrix, not every theoretically possible experiment. Full runtime test suite, full 470-question LongMemEval, domain-specific medical/legal/financial benchmark sets, real agent orchestration, real multilingual model comparison, LLM fallback, and 100M-scale expansion were not evaluated. No test supports a new default retrieval policy yet. All tests are local, the local research directory contains scripts, compressed metric-only rows, summaries and paired confidence intervals; no production commit or default change was made. The research-only artifacts are submitted together for review.
