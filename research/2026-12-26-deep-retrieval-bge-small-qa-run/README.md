---
date: 2026-12-26
agent: claude
area: benchmarks
status: done
related: [PR #92, PR #93, research/2026-12-26-embedder-comparison, research/2026-12-26-deep-retrieval-qa-run]
summary: Paid LoCoMo J score for deep_retrieval() with bge-small-en-v1.5 (77.99 J, 56.61 F1) — essentially flat vs potion-base-8M's 77.92 J, despite bge-small packing more evidence
---

# `deep_retrieval()` scored with `bge-small-en-v1.5`

## Question

`research/2026-12-26-embedder-comparison/` found that swapping the default
Model2Vec `potion-base-8M` embedder for `SentenceTransformerEmbedder`'s
default (`bge-small-en-v1.5`) packs more gold evidence into context for
every LoCoMo category (question-level full coverage 87.6% -> 91.9%), at a
real cost (~28x slower `add()`, ~6x peak RSS). That was a free, no-LLM
evidence-recall measurement — it didn't say whether the extra evidence
actually produces more *correct* answers. This run answers that directly.

## Setup

Same config as `research/2026-12-26-deep-retrieval-qa-run/` (the
potion-embedder baseline), with only the embedder swapped:

```
python3 benchmarks/qa_bench.py --systems nomem --budget 4000 \
  --retrieval-top-k 200 --search-pool 200 --archival-ratio auto \
  --embedder bge-small --provider openai --workers 8
```

gpt-4o-mini reader + judge, all 1,540 LoCoMo QA pairs (1,533 answerable +
adversarial). Needed `benchmarks/qa_bench.py --embedder bge-small` (PR #93)
since the harness only supported `potion`/`none` before.

## Result

| embedder | J | F1 | gold_in_context |
|---|---|---|---|
| potion-base-8M (default) | 77.92 | 56.22 | 69.7% |
| bge-small-en-v1.5 | **77.99** | **56.61** | **71.6%** |

By category J: single-hop 85.73 (vs 86.56), temporal 77.88 (vs 77.57),
multi-hop 63.83 (vs 61.35), open-domain 52.08 (vs 52.08, unchanged).

**Essentially flat.** +0.07 J and +0.39 F1 are within the noise of a
single held-out run (no bootstrap CI computed here, but the 2026-12-21
sweep's bootstrap widths on comparable sample sizes were several points
wide) — not a measurable win, despite `gold_in_context` moving +1.9pts in
the same direction as the free evidence-packing audit predicted. Multi-hop
moved the most (+2.48 J), matching the free audit's finding that
multi-hop benefits most from the stronger embedder; open-domain, the
other flagged weak category, didn't move at all.

Cost: 6,885,416 input + 11,362 output tokens (gpt-4o-mini) = **~$1.04**.

## Interpretation

More evidence reaching the context window doesn't reliably turn into more
correct answers at this budget — the reader/judge stage (or residual
ranking/ordering effects within the packed context) is absorbing most of
the gain that the free evidence audit predicted. Given bge-small's real
cost (~28x slower `add()`, ~6x peak RSS, see
`research/2026-12-26-embedder-comparison/`) for a result indistinguishable
from noise on LoCoMo J, **this doesn't support switching the default
embedder, or adding bge-small as an opt-in for accuracy's sake.** It
remains available as a general opt-in (`SentenceTransformerEmbedder`) for
users who want it for other reasons; it isn't recommended here on
accuracy grounds.

Single, held-out run — not re-validated on LongMemEval, and not re-run to
compute a bootstrap confidence interval against the potion baseline.
