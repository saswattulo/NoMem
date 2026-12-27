---
date: 2026-12-26
agent: Claude Sonnet 5.5 (NoMem project thread, "Prioritize NoMem improvement roadmap")
area: retrieval
status: tried
related:
  - research/2026-12-21-locomo-budget-qa-sweep.md
  - research/2026-12-25-deep-retrieval-evidence-audit/README.md
  - PR #90
summary: First real LLM-judged LoCoMo score for NoMem.deep_retrieval() exactly as shipped (4K, retrieval_top_k=200, pool=200, archival_ratio="auto") -- J 77.92, F1 56.22, essentially flat vs the 2026-12-21 sweep's 78.5 (which never set archival_ratio). Cost ~$1.12, about double the ~$0.55 estimate.
---

# deep_retrieval() LoCoMo J/F1, scored exactly as shipped (2026-12-26)

## Why

`research/2026-12-25-deep-retrieval-evidence-audit/` found that
`NoMem.deep_retrieval()`'s headline 78.5 J (from the 2026-12-21 sweep,
`research/2026-12-21-locomo-budget-qa-sweep.md`) never actually exercised
`archival_ratio="auto"` — that sweep's `qa_bench.py` invocation had no way
to set it, so it ran at the constructor's 0.3 default. The preset's own
score, with `archival_ratio="auto"` actually set, had never been measured.
Saswat approved this run on 2026-12-26 alongside the free embedder
comparison (`research/2026-12-26-embedder-comparison/`), asking that the
per-question rows be kept this time (the 2026-12-21 sweep's rows were
never saved anywhere, which blocked a wrong-answer breakdown — see PR #83
and the 2026-12-25 audit).

PR #90 added the missing `--archival-ratio` flag to `qa_bench.py` to make
this run possible at all.

## Method

```
python benchmarks/qa_bench.py --systems nomem --budget 4000 \
  --retrieval-top-k 200 --search-pool 200 --archival-ratio auto \
  --embedder potion --provider openai --workers 8
```

gpt-4o-mini answers and judges, one run, temperature 0, 1,540 questions
(all LoCoMo questions qa_bench.py evaluates, not the audit's 1,533
"answerable" subset — this is qa_bench.py's own standard set, matching
every other J/F1 number in this repo's benchmarks).

## Results

| | `deep_retrieval()` (archival="auto") | 2026-12-21 sweep's "4K, K200/pool200" (archival=0.3 default) |
|---|---:|---:|
| J | **77.92** | 78.5 |
| F1 | **56.22** | 56.3 |
| gold_in_context (LLM-free proxy) | 69.7% | — not reported in that sweep |

By category J: single-hop 86.56, temporal 77.57, multi-hop 61.35,
open-domain 52.08.

`archival_ratio="auto"` makes essentially no difference to the J/F1
headline at this budget/depth — both numbers are within a point of each
other, consistent with the existing finding
(`research/2026-12-21-cost-aware-packing/`, `docs/decisions.md`
2026-12-21) that adaptive archival allocation and cost-aware packing help
LongMemEval more than LoCoMo, and can cost LoCoMo slightly on other
context-recall metrics. This is a single run each, no bootstrap CI (the
original sweep didn't carry one either); not a claim that the two configs
are statistically distinguishable or indistinguishable.

**Cost:** $0.15/1M input + $0.60/1M output (gpt-4o-mini pricing) on
7,421,367 input / 17,931 output tokens (answer and judge calls combined,
since the judge model equals the answer model) = **~$1.12**, roughly
double the ~$0.55 estimate given before the run (that estimate was based
on the 2026-12-21 sweep's *per-config* average across 4 configs at mixed
budgets; this run is one config at the largest budget in that sweep, 4K,
which is the more expensive end).

## Per-question data (kept this time, not committed here)

Full per-question rows (question, context, gold, answer, judge verdict,
correct, F1 — `qa_bench.py`'s own `*_rows.jsonl` output) saved to
`/mnt/project-files/qa-bench/2026-12-26-deep_retrieval-rows.jsonl`
(24 MB, raw question/context text, so kept out of the repo per the
`research/` no-raw-text convention). This is exactly the kind of file the
2026-12-21 sweep lost; keeping it this time unblocks a future
in-context-but-wrong (bucket D) breakdown without re-running anything.

## Decision

Not a decision to change any default. First real, reproducible score for
the shipped preset; reported to Saswat alongside the embedder comparison.
