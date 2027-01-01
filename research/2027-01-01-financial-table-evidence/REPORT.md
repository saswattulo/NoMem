# Financial evidence study · do not promote table-aware segmentation

At the same 4,000-token budget, table-aware segmentation reached more relevant pages but **reduced packed evidence-item recall by 7.14 percentage points**. The paired 95% interval was −15.22 to 0.00 points. No question improved, two regressed and 19 tied. The interval includes zero. The study provides no evidence of the required gain and does not establish a general negative effect on financial QA.

Keep the fixed 220-word reference for this comparison. No production default change, paid reader or merge. Both arms used the same canonical evidence and all 26 filings. No prior benchmark sweep was repeated.

[Development aggregates](results-dev.json) · [Held-out aggregates](results-test.json) · [Evidence and code freeze](freeze.json)

## Held-out promotion decision

| Preregistered check | Observed | Decision |
|---|---|---|
| ≥12/21 mapped questions and ≥6 companies | 21/21 across 8 companies | Pass |
| Packed item gain ≥5 pp and lower 95% bound above zero | −7.14 pp, lower bound −15.22 pp | Fail |
| Complete-question coverage does not fall | 2/21 → 1/21 | Fail |
| Build p95 ratio ≤1.25 | 0.840 | Pass |
| No counted overruns, observed isolation violations or missing source words | 0 of each across both splits | Pass |

The gate requires every check. Cost was **$0**, with no API calls. Nine tests and 92 paired-arm query builds completed, each with an independent candidate search and a native context build. There were 46 distinct questions. Session checks used an empty active session and tenant checks used a same-text foreign decoy. No observed violation establishes only the tested behavior.

## Source coverage and evidence

B denotes fixed chunks and T the frozen table-aware policy. Item recall averages each question's fraction of fully covered items. Word recall averages each question's fraction of unique required source positions covered. Complete counts require all items on the question. Repeated headers earn credit only once. Page recall is a separate, less restrictive metric.

| Split / arm | Candidate item | Candidate word | Candidate complete | Packed item | Packed word | Packed complete | Packed page |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dev B | 91.33% | 91.83% | 22/25 | 48.00% | 48.87% | 12/25 | 54.00% |
| Dev T | 60.00% | 80.47% | 15/25 | 32.00% | 46.45% | 8/25 | 68.00% |
| Test B | 78.57% | 83.32% | 15/21 | 11.90% | 15.27% | 2/21 | 26.19% |
| Test T | 4.76% | 53.73% | 1/21 | 4.76% | 18.49% | 1/21 | 59.52% |

| Cohort | Questions / companies | B → T packed item recall | Paired delta in pp [95% interval] |
|---|---:|---:|---:|
| Dev, all | 25 / 3 | 48% → 32% | −16.00 [−25.00, 0.00] |
| Dev, automatic | 10 / 3 | 30% → 30% | 0 [0, 0] |
| Dev, newly adjudicated | 15 / 3 | 60% → 33.33% | −26.67 [−33.33, 0.00] |
| Test, all | 21 / 8 | 11.90% → 4.76% | −7.14 [−15.22, 0.00] |
| Test, automatic | 4 / 3 | 25% → 25% | 0 [0, 0] |
| Test, newly adjudicated | 17 / 8 | 8.82% → 0% | −8.82 [−18.75, 0.00] |

Intervals use 5,000 paired company-cluster resamples (seed 20270101). Few companies, tied outcomes and the very small automatic subset make the intervals descriptive. Zero-width intervals reflect observed ties, not proof of equivalence. No changes were made after development.

### Where evidence was lost

On test, B lacked complete candidates for 6 questions and lost completeness during packing for another 13. T lacked complete candidates for 20 and lost none of the **one** remaining complete candidate set. On development, corresponding candidate gaps were 3 and 10, with packing losses of 10 and 7. The smaller packing-loss count for T does not show better packing. Most failures had already occurred at retrieval.

The annotation unit matters. Full-page word coverage was required by 26/33 test items versus 6/29 development items. A post-run fragmentation diagnostic counted blocks containing at least one required word position unique to that block within the representation. These blocks are indispensable for complete coverage even if repeated headers are recovered elsewhere. On test the median lower bound rose from 1 block to 11, with 29/33 items requiring at least three layout blocks versus none for B. This is consistent with severe fragmentation at K200. It does not isolate fragmentation from ranking effects. More partial page matches and higher packed word recall did not recover more whole items.

A fresh evaluation should independently label the minimal sufficient source rows, periods and units alongside the full original annotations before retrieval. Do not relabel this holdout to select another policy. This study did not assess OCR, general PDF extraction, numerical correctness, reader accuracy or official FinanceBench QA.

## Latency, ingestion and budget

| Split / arm | Blocks | Total ingest s | Search p50 / p95 ms | Native build p50 / p95 ms | Mean candidates / packed | Mean / max tokens |
|---|---:|---:|---:|---:|---:|---:|
| Dev B | 2,336 | 2.71 | 9.96 / 16.58 | 5,365 / 7,187 | 163.12 / 15.12 | 3,583 / 3,600 |
| Dev T | 3,990 | 3.61 | 11.68 / 30.49 | 5,349 / 6,515 | 179.52 / 21.80 | 3,590 / 3,600 |
| Test B | 8,140 | 9.06 | 13.69 / 25.63 | 6,791 / 9,220 | 197.81 / 14.86 | 3,578 / 3,597 |
| Test T | 11,485 | 11.56 | 20.48 / 25.09 | 6,491 / 7,748 | 200.00 / 19.38 | 3,589 / 3,600 |

Development included 8 filings, 888 pages and 416,941 words. Test included 18 filings, 2,754 pages and 1,493,488 words. T emitted 1,165 and 2,477 table blocks respectively and repeated 2,001 and 3,931 words. Both representations retained all source positions.

## Evidence adjudication and reproducibility

The [original protocol](README.md) was executed from research commit `feddf0812ce2c18e9721e2fb72c8a4cbb38676fb` on NoMem v0.10.0 `e084817b0b43c5903451e8b5cf1ad8fd97deef57`. [Freeze manifest](freeze.json) committed at `704de9d1c97ba033976b078687fce7faf08f4150` before running retrieval. The same code, labels and parameters were used in both splits. The development run was diagnostic. The held-out split was evaluated once.

**Provenance.** All 71 files in the private #102 checksum inventory passed. The preparation script separately checked [FinanceBench](https://github.com/FinancialDiets/FinanceBench/tree/cc39aeb4afdf33909ee1412188bf89035950c2eb) metadata, normalized mappings and all 26 PDF → text hash pairs against [the pinned manifest](pinned_finance.json). The earlier 220-word messages and automatic gold block IDs matched wherever #102 had a normalized record. The previously excluded filing was included from its verified source. This is a subset of Islam et al. (2023), not an official FinanceBench score.

**Review procedure.** The original exact rule aligned 10/25 development and 4/21 held-out questions completely. For each remaining item a single reviewer (Codex) inspected the specified PDF page rendered locally with Poppler, the annotated snippet, and numbered words from the pinned layout text. Normalized sequence differences and character counts helped check endpoints and distinguish typography from substantive discrepancies. The review used no retrieval outputs or reference answers. The page in the annotation was fixed. Source dates split across header lines, displaced footnote markers, currency glyphs, dashes, trademarks and bullet separators were checked against the PDF. Source punctuation, signs, periods and units were retained. The matching target was the full annotated evidence, including broad statement extracts, never a selected answer cell. Where an annotation ran from the first to the last page word, all were required. No page was credited simply for containing the answer or a nearby row. Visual alignment cannot establish that an annotation is sufficient to answer a question.

All 16 development and 25 held-out review items received verified ranges. No unresolved, unsupported or dropped questions. A second independent reviewer was unavailable. The broad labels, especially full statements, can favor representations needing fewer blocks to cover them. Treat the expanded coverage as exploratory pending independent review. The private review record is needed to reproduce the exact adjudication, and its hash is in the freeze manifest. Neither record-level data nor page images are published.

**Environment.** Linux, AMD EPYC 7763, two-CPU quota, 8 GiB memory limit, Python 3.12.14, UTC. Poppler 26.05.0 for viewing only, no re-extraction. All nine [dependency pins](pinned_artifacts.json) matched, including Model2Vec 0.13.0, model2vec-rs 0.6.1, NumPy 2.5.5, tokenizers 0.22.2 and tiktoken 0.14.0. The original local Potion base 8M files passed size and SHA256 checks. The original o200k_base cache was reused (SHA256 `446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d`). No model downloads or provider calls. All nine constructed tests passed.

Follow the README commands with a fresh private output directory outside the checkout and verified input tree. The representation hashes use SHA256 of each arm's block arrays in frozen filing order, one compact JSON array per line, sorted keys, UTF-8 and LF. Frozen split hashes cover the complete private inputs, including queries and evidence. The evaluator checked both split hashes and source policy hashes. Publication checks separately reconstructed representation hashes, tested every required source position for coverage and reconciled every query/arm pair to the frozen filing, group, item and block counts.

**Aggregation.** The JSON exports preserve the evaluator's summaries and add search medians, mean candidate/packed counts, complete counts, maximum counted tokens, block totals, median filing ingest and an anchor census. Ingestion is counted once per filing and arm. Candidate audit search and native context construction were timed separately. The latter includes its own search. Sequential CPU execution alternated arm order by filing, with one OpenMP/OpenBLAS thread and tokenizer parallelism disabled. The first query follows session-isolation checks. These are single-run measurements with few tail observations, not service latency guarantees. Counts use the exact local encoding plus estimated chat framing. The budget check independently recounted all returned messages.
