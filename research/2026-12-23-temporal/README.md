---
date: 2026-12-23
area: retrieval
status: tried
related:
  - research/2026-12-21-locomo-budget-qa-sweep.md
  - research/2026-12-05-locomo-failure-analysis/README.md
summary: 4K native-context temporal anchor selection and display-order ablation; near-zero recall gain and slightly worse evidence placement. No paid QA or production change.
---

# Temporal-aware context selection at 4K

## Motivation
The completed paid sweep found a temporal J regression at 8K (78.8 to
73.5). Rather than increase context or repeat it, we test whether an
event-linked temporal anchor can select or position more evidence within
the 4K/K200/pool200 preset. This is an offline retrieval/placement test,
not an answer-accuracy experiment. Original paid per-question rows are
still needed to link these metrics to reader failures (PR #83).

## Method
Checked the Python source blobs under nomem/ and the LoCoMo ingest harness
against main commit `228ad5a5a74cf2a5478aae30236d1a1e3d4438e7`. Test on all
1,531 LoCoMo category 1–4 questions with resolvable gold evidence, including
320 temporal questions (distinct from the paid 1,540-question denominator).
Pinned dataset SHA-256 `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`.

Fixed budget 4,000 ApproxCounter tokens; K200/pool200, auto archival allocation
(max .9), rank packing, standard date annotations and captions, UTC,
one SQLite store per conversation. Official Model2Vec was not installed;
use the previously explored cached Potion-base-8M WordPiece mean-pooling
fallback (local_potion.py). It is not the official runtime and is not
asserted encoder-identical. Model hashes:
- weights f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2
- tokenizer e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50
- config 2a6ac0e9aaa356a68a5688070db78fc3a464fefe85d2f06a3718687553

The gate is the existing asks_when(query), not the benchmark's category.
An anchor is a candidate with a resolved time expression and at least one
non-stopword query term in its body, after removing the speaker prefix.
Four preselected arms, implemented by research-only subclass overrides:
- **base:** original native assembly, which already boosts time expressions
  in first-stage retrieval.
- **select:** multiply the packing priority of an anchor by 1.35;
  original relevance rank, candidate pool and archival allocation unchanged.
- **order:** select exactly the same memories as base; preserve the first
  retrieved item and move up to five strongest remaining anchors to the
  front of the archival block, preserving the relative order of the rest.
- **combined:** both changes.

No gold answer, gold evidence, or question category enters the policy.
No change to non-gated questions by construction: their baseline is reused;
268 questions gated, including 256 temporal and 12 other questions.
Gated arm execution order rotates by question index. Native context building,
not packed search, is used. Actual separate builds: 2,335 = 1,531 + 3×268.
All passed independent message recount <= 4,000 and no retrieved/working
ID overlap checks; order-only comparisons additionally assert identical
selected ID sets, token counts and evidence coverage.

Evidence recall is the mean per-question fraction of unique gold turns
present verbatim or with resolved dates (substring match). Placement
metrics count recovered gold turn first-occurrence midpoints in the first
25% (front) or first/last 25% (edge) of rendered text by character offset,
including missing gold turns in the denominator. This is an ApproxCounter-
compatible position proxy, not a tokenizer-specific position or a measure
of reader attention. Substring matching can count quotes or duplicates.
Conversation-cluster paired percentile bootstrap: 10,000 replicates, seed
20261223, exploratory intervals (10 clusters, multiple comparisons).

## Results
All percentages refer to evidence, **not J**.

| Policy | Overall recall | Temporal recall | Temporal all-evidence | Temporal front | Temporal edge | Gated build p50 ms |
|---|---:|---:|---:|---:|---:|---:|
| base | 90.53 | 95.49 | 92.81 | 87.47 | 88.83 | 79.57 |
| select | 90.56 | 95.65 | 93.13 | 87.47 | 88.98 | 89.16 |
| order | 90.53 | 95.49 | 92.81 | 86.85 | 88.20 | 83.75 |
| combined | 90.56 | 95.65 | 93.13 | 86.85 | 88.36 | 90.57 |

- Selection improves temporal recall on **one** question, regresses zero,
  leaves 319 unchanged. Delta +0.156 pp, paired exploratory CI [0.00, 0.49].
  No gain on front-quarter coverage. Changes 93 of the 320 temporal contexts.
- Ordering preserves coverage but reduces front and edge temporal recall by
  0.625 pp (one improved, three worsened, 316 unchanged; CI [-1.57, 0.00]).
  Changes 253 temporal contexts.
- Combined offers no more recall than selection alone, and slightly worsens
  placement metrics vs base. Mean counted context length near 3,970 in every arm.
- Reported latency is descriptive concurrent native-build timing, not isolated
  service latency. Compare gated latencies (all four separately measured).
- Baseline evidence recall reproduces the previous exploratory K200 value
  to two decimals. It is already very high for temporal questions, so a
  simple date-selection boost has limited headroom. This does not establish
  that the paid reader had sufficient evidence on every wrong answer.

## Decision
Do not promote these heuristics to production or spend on their full paid
QA runs now. Their intended intermediate metrics do not materially improve.
The next worthwhile investigation is to recover the original scored QA
rows and inspect actual temporal wrong answers, distinguishing missing
evidence, reported date vs event date, multiple conflicting dated facts,
time arithmetic, and judge errors. If the failures support it, test a
single more targeted date-disambiguation/context-assembly change under 4K
with the same reader, judge and prompts; reuse unchanged cached requests.
A 4K evidence position proxy is not a test of the 8K lost-in-the-middle
hypothesis. No accuracy or causal claims from this experiment.

## Reproduce
From the pinned source, with its benchmark data and model:
```sh
export TZ=UTC OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
DIR=research/2026-12-23-temporal
python "$DIR/experiment.py" --data benchmarks/data/locomo10.json \
    --model "$MODEL" --local --workers 6 --out /tmp/temporal-rows.json
python "$DIR/analyze.py" /tmp/temporal-rows.json /tmp/temporal-summary.json
```
Omit --local for the official Model2Vec runtime; --archival 0.3 allows a
separate fixed-allocation check after the paid sweep's exact configuration
has been established. The experiment compiled, passed a one-conversation
smoke test, and passed full-run invariants. Pytest was unavailable.
Only source and aggregate summary are tracked; no transcripts, questions,
answers, credentials, or per-question output. Zero paid calls.
