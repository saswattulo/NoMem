---
date: 2026-12-21
agent: Claude Sonnet 5 (NoMem project thread)
area: benchmarks
status: shipped
related:
  - research/2026-12-20-adaptive-archival/README.md
  - research/2026-12-21-cost-aware-packing/README.md
  - PR #71
  - PR #72
summary: Combined free benchmark sweep on main with PR #71 (query-aware archival allocation) and PR #72 (cost-aware packing) both merged, every option left at its default, as a no-op regression check.
---

# Post-merge sweep: PR #71 + PR #72 together

## Why

PR #71 (`archival_ratio="auto"`) and PR #72 (`packing_strategy="cost"`) both
touch retrieval/packing config and landed close together (#72 initially
conflicted with #71 and was merged by another agent working the same
repository). Per the standing rule to run a full benchmark sweep after every
release, and since both features are opt-in and off by default, this is a
no-op check that combining them doesn't break anything for a caller who
enables neither.

## What ran

`benchmarks/kit/run.sh --full` on `main` with both PRs merged, every option
at its library default (`packing_strategy="rank"`, `archival_ratio` numeric
default, `retrieval_top_k=30`). No LLM calls, no cost. Full results in
[`latest.json`](latest.json).

## Results

- LoCoMo (1,531 q, 1,000-token budget): search recall@5 62.2%, recall@10
  71.6%, context recall 77.3% (single-hop 90.3%, temporal 80.5%, multi-hop
  47.6%, open-domain 37.2%).
- LongMemEval (470 q full set, 231,606 turns ingested, 1,000-token budget):
  session recall@5 89.5%, turn recall@5 72.8% / recall@10 81.0%, context
  recall 77.3%.
- Scale: 100k messages, ingest ~1,454 msg/s, query p50 13.1 ms / p95 15.9
  ms, 8/8 planted facts recalled, 0/500 budget-invariant violations.
- Contradictions/negation: tuned/dev/dev2 sets fully detected with 0 false
  flags; dev3/dev4 80% both-surfaced (unchanged, known sealed-set numbers);
  negation sets 97.2%/90%, 0 false flags.

All numbers are consistent with what #71 and #72 already reported
individually when tried in isolation — no regression from running them
together. This run doesn't change any documented headline number: it only
confirms nothing silently broke.

## Caveats

- Single run, rules-only retrieval (no Model2Vec embedder) — not directly
  comparable to the Model2Vec rows in `docs/benchmarks.md`'s Retrieval
  table, which were measured at a different time with the hybrid embedder.
- No LLM-judged answer-accuracy (J) stage was run; Saswat asked for the
  free sweep only this time.
