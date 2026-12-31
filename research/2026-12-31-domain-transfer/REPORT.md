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

From unrounded values, V gained 0.30 percentage points (paired 95% interval 0.00 to 0.80, 5,000 document-cluster draws). Two improved, one regressed, 88 tied. Both arms missed at least one candidate in two queries and lost evidence during packing in three others. Both completed 86/91. All 37 single-span and 31 double-span queries were complete. Among 23 queries requiring three or more spans, packed recall moved from 88.82% to 90.02%. Contradiction (23) stayed at 96.27%, Entailment (68) moved from 97.48% to 97.89%. No positive lower bound or two-point gain. Better early ranks did not increase complete coverage.

| Arm | Search p50 / p95 ms | Build p50 / p95 ms | Ingest spans/s | Peak RSS MiB |
|---|---:|---:|---:|---:|
| P | 3.23 / 5.33 | 189.86 / 896.87 | 1,065 | 216 |
| V | 3.15 / 5.55 | 186.67 / 897.94 | 1,040 | 215 |

## BioASQ

The official Task 14b training link redirected to login. No authorized release and associated licensed complete abstracts were available. No biomedical benchmark run. The adapter has fixture coverage for connected components, missing sources, unique span alignment and disjoint distractors. A separate noncommercial research alternative, subject to use and abstract rights, is [SciFact](https://huggingface.co/datasets/allenai/scifact) (CC BY-NC 2.0). Use annotated train/dev evidence sentence indices and full abstracts, not its unlabeled test split. It would measure scientific claim evidence, not BioASQ QA.
