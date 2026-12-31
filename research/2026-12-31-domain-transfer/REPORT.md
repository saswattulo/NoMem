# Frozen domain transfer audit

Research only. Native guarded NoMem v0.10.0 with 4,000 counted tokens and K200. **Evidence recall is not answer accuracy.** No LLM calls or API costs. These small seeded holdouts cannot establish domain-wide performance. [Protocol](PROTOCOL.md) · [Reproduction](REPRODUCE.md) · [Conditional reader costs](QA-COST.md)

## ContractNLI

The official train/dev/test splits contained 423/61/123 disjoint document IDs, each with 17 annotations. Initial strict conversion rejected blank spans. The corrected adapter preserves all original indices, omits 536/63/138 whitespace-only spans respectively, and excludes one development question citing a blank. Zero overlapping spans. The seeded cohorts cover 3/61 dev and 10/123 test documents. The hypotheses repeat across splits. This tests new documents, not new legal concepts. Each independent document had a same-text foreign-user decoy and an empty active session.

The ScriptCounter smoke completed 51 queries. Exact-counter development used 51 queries including 25 with evidence. Rules and hashing each packed 89.87% macro recall. Potion and Potion plus vocabulary tied at 93.73%. BGE reached 100% R@200 but packed 91.20%, with 80% complete versus Potion's 84%. BGE p95 context latency was 2,808 ms versus 2,078 ms for Potion. Keep BGE diagnostic.

### Legal holdout

170 paired queries, 91 with evidence and 79 NotMentioned controls. The controls contribute to latency and token measures only. All 130 expanded queries and 40 unchanged queries were retained. P is Potion. V adds the frozen legal vocabulary.

| Arm | R@5 | R@20 | R@200 | Packed | Pooled | Complete | Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| P | 58.16% | 88.01% | 98.69% | 97.17% | 89.85% | 94.51% | 2,305 |
| V | 62.86% | 89.79% | 98.69% | 97.48% | 90.36% | 94.51% | 2,309 |

From unrounded values, V gained 0.30 percentage points (paired 95% interval 0.00 to 0.82, 5,000 document-cluster draws). Two improved, one regressed, 88 tied. Both arms missed at least one candidate in two queries and lost evidence during packing in three others. Both completed 86/91. All 37 single-span and 31 double-span queries were complete. Among 23 queries requiring three or more spans, packed recall moved from 88.82% to 90.02%. Contradiction (23) stayed at 96.27%, Entailment (68) moved from 97.48% to 97.89%. No positive lower bound or two-point gain. Better early ranks did not increase complete coverage.

| Arm | Search p50 / p95 ms | Build p50 / p95 ms | Ingest spans/s | Peak RSS MiB |
|---|---:|---:|---:|---:|
| P | 3.23 / 5.33 | 189.86 / 896.87 | 1,065 | 216 |
| V | 3.15 / 5.55 | 186.67 / 897.94 | 1,040 | 215 |

## BioASQ

The official Task 14b training link redirected to login. No authorized release and associated licensed complete abstracts were available. No biomedical benchmark run. The adapter has fixture coverage for connected components, missing sources, unique span alignment and disjoint distractors. A separate noncommercial research alternative, subject to use and abstract rights, is [SciFact](https://huggingface.co/datasets/allenai/scifact) (CC BY-NC 2.0). Use annotated train/dev evidence sentence indices and full abstracts, not its unlabeled test split. It would measure scientific claim evidence, not BioASQ QA.

## FinanceBench public sample

The company split selected 25 development questions (3 companies, 8 filings) and 21 test questions (8 companies, 18 filings) from 150. Of 888 development and 2,754 test pages, 1 and 34 respectively had no extracted text. No OCR. Ten development questions mapped exactly and 15 only to pages. Four test questions mapped exactly, 16 only to pages, and one failed verification. The latter filing has no other query, leaving 17 test filings. These exclusions concern mapping, independent of retrieval results. The JSON field no_gold includes page-only cases, which are not negatives. No FinanceBench rows released.

Development exact macro recall was 20% R, 20% H, 30% P, 40% V and 30% S. Ingest for 2,336 blocks took 2.19 s P versus 1,945 s S. These are observed native sequential costs with per-message indexing and neighbor updates, not optimized batch throughput. S provided no packed recall advantage over P.

| Test measure | Potion | With vocabulary |
|---|---:|---:|
| Exact block R@5 / R@20 / R@200 | 25 / 25 / 100% | 25 / 50 / 100% |
| Exact packed macro / pooled | 25 / 25% | 25 / 25% |
| Complete exact evidence | 1/4 | 1/4 |
| Page R@200 | 95% | 97.5% |
| Packed page recall | 27.5% | 32.5% |
| All required pages represented | 4/20 | 4/20 |
| Mean counted tokens | 3,578 | 3,583 |
| Search p50 / p95 ms | 10.49 / 13.92 | 9.95 / 14.00 |
| Context p50 / p95 ms | 5,124 / 5,970 | 5,095 / 5,852 |
| Ingest blocks/s | 1,157 | 1,197 |
| Peak RSS MiB | 231 | 231 |

Nine queries expanded. All four exact cases were numeric, from just three companies. Three missed during packing in both arms despite full candidate coverage. The zero paired delta and degenerate bootstrap interval cannot establish equivalence. Across 20 verified questions, page recall improved by 5.00 points (95% interval 0.00 to 11.11, 8 companies). The numeric proxy group (19) moved from 26.32% to 31.58% page recall. The single date proxy stayed at 50% with no exact mapping. Any block on the page counts for this secondary metric, so it cannot establish snippet retrieval or answer correctness.

## Decision and audit trail

Keep the existing defaults. Neither primary comparison passed the two-point and positive-interval gate. The p95 ratios were 1.001 legal and 0.980 finance, within the 1.25 ceiling. Only the seeded subsets were evaluated. Do not average across domains or infer effects on unfamiliar hypotheses, other languages or longitudinal memory. Prioritize independent table-aware finance mapping validation and test packing on fresh multi-block cases before deeper search or a paid reader. No paid-stage approval requested.

All 760 exact-counter query builds (380 development and 380 test) completed across 14 runs with no observed scope assertion failures or counted budget overruns. The separate 51-query smoke is excluded. Native search timing is separate from build time, which includes its own retrieval. The query after the scope check is the first measured one. See [legal development](results/legal-dev.json), [legal test](results/legal-test.json), [finance development](results/finance-dev.json) and [finance test](results/finance-test.json) for detailed breakdowns, including first vs later query latency, labels, evidence counts and expansion strata. The paired comparison uses 5,000 cluster draws seeded 20261231. No original text, prompts or answers appear in these files. Full runtime tests and prior conversational benchmarks were outside scope.
