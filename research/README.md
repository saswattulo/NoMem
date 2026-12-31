# Research notes

Raw research output — deep-research reports, failure analyses, literature
reviews, benchmark experiments that didn't ship — dumped here by whichever
agent (this project's threads, external deep-research tools, Saswat himself)
produced them. The goal is to stop re-running research that's already been
done: this folder exists because PR #66's entity-carryover ranker experiment
nearly duplicated work already captured in an earlier recall-gap note, and
was only caught by chance cross-checking.

**This folder is not a canonical source.** It holds working notes, not
conclusions. The canonical logs are:

- [`docs/decisions.md`](../docs/decisions.md) — why NoMem is the way it is,
  one dated entry per decision actually made.
- [`CHANGELOG.md`](../CHANGELOG.md) — what shipped, per release.
- [`content/docs/`](../content/docs/) — canonical current numbers and
  architecture, for agents writing external content about NoMem.
- [`docs/research.md`](../docs/research.md) — the public-facing design
  rationale and headline results page.

A finding that leads to a real change still needs its own entry in
`docs/decisions.md` and `CHANGELOG.md` as usual (see
[`CONTRIBUTING.md`](../CONTRIBUTING.md)). The file you add here is the raw
material behind that entry, kept for whoever investigates the same area
next.

## If you are an agent about to drop research output here

1. **Search first.** Before you start researching or experimenting, check
   whether this has been looked at already:

   ```bash
   grep -ril "<topic keywords>" research/
   ls research/
   ```

   Read anything that overlaps. If your findings mostly repeat an existing
   file, don't write a new one — update the existing file's frontmatter
   (`status`, `related`) and add a short dated note instead.

2. **Name your file** `YYYY-MM-DD-topic-slug.md` (date you produced it,
   kebab-case topic), directly in `research/`. If your output is more than
   one file (scripts, data, intermediate results alongside a write-up), make
   a directory instead: `research/YYYY-MM-DD-topic-slug/` with a `README.md`
   inside it carrying the frontmatter below, plus whatever else you need.
   Don't invent a different top-level location for research output.

3. **Start the file with this frontmatter**, filled in:

   ```yaml
   ---
   date: 2026-12-20          # when you produced this, not when it's merged
   agent: Claude Sonnet 5.5 (NoMem project thread)   # model/agent and context, be specific
   area: retrieval           # one of: retrieval, conflicts, temporal, scaling,
                              # product, benchmarks, security, docs, other
   status: proposed          # see statuses below
   related:
     - research/2026-12-05-llm-free-robustness-findings.md
     - PR #66
   summary: One line, what this is and the headline finding.
   ---
   ```

   `status` values:
   - `proposed` — written up, not yet tried.
   - `tried` — implemented and measured, outcome recorded in the file.
   - `shipped` — tried and merged; link the PR in `related` and also add
     the usual `docs/decisions.md` / `CHANGELOG.md` entries.
   - `parked` — tried or proposed, deliberately not pursued now; say why.
   - `superseded` — a later file or decision replaced this one; link it in
     `related`.

   When a file's status changes later (e.g. `proposed` → `shipped`), edit
   that file's frontmatter rather than leaving it stale.

4. **Cross-link.** Put every related research file, issue, or PR number in
   `related`. If your work builds on, contradicts, or repeats part of an
   earlier file, say so in the body too, not just the frontmatter — the
   next reader needs to know *why* without opening both files.

5. **Write for the next agent, not just for Saswat.** State sources,
   confidence, and what's unverified (see the existing files for the style:
   effort/latency estimates are marked as such, vendor-reported numbers are
   flagged). Don't present an untested idea as a finding.

## What's here

- [`2026-12-05-llm-free-robustness-findings.md`](2026-12-05-llm-free-robustness-findings.md)
  — ranked web-research report on LLM-free robustness techniques (multi-hop,
  temporal, contradiction/knowledge-update, preference/aggregation,
  engineering/eval, competitor ideas). Predates this convention; retrofitted
  with frontmatter. Several items shipped as later PRs (see its `related`
  list and `docs/decisions.md`).
- [`2026-12-05-locomo-failure-analysis/`](2026-12-05-locomo-failure-analysis/)
  — reproduces a saved LoCoMo run exactly and classifies every wrong answer
  (bad gold / not retrieved / retrieved but not packed / in context but
  still wrong), plus index-time and reranking experiments on top of it.
  Predates this convention; retrofitted with frontmatter.
- [`2026-12-20-token-budget-sweep/`](2026-12-20-token-budget-sweep/)
  — systematic 250–8k context-token budget sweep, native vs packed retrieval,
  rules-only vs Model2Vec hybrid, LoCoMo + sampled LongMemEval.
- [`2026-12-20-retrieval-ablation/`](2026-12-20-retrieval-ablation/)
  — depth/pool/archival allocation, cost-aware and diversity packing,
  adaptive budgets, latency, conditional reranking and paired intervals.
- [`2026-12-20-product-and-research-directions.md`](2026-12-20-product-and-research-directions.md)
  — proposed product positioning and next research/evaluation questions.
- [`2026-12-20-longmemeval-qa-pilot/`](2026-12-20-longmemeval-qa-pilot/)
  — CPU-only downstream QA pilot with a fixed local reader and judge.
- [`2026-12-20-adaptive-archival/`](2026-12-20-adaptive-archival/)
  — paired validation of opt-in query-aware archival reservation, holding
  adaptive Top-K constant, with recent/archival token trade-offs and
  restart-safe per-group measurements.
- [`2026-12-21-cost-aware-packing/`](2026-12-21-cost-aware-packing/)
  — opt-in token-aware native archival packing, paired budget sweeps and
  a disjoint LongMemEval-S sample to check generalization.
- [`2026-12-21-locomo-budget-qa-sweep.md`](2026-12-21-locomo-budget-qa-sweep.md)
  — paid LLM-judged LoCoMo sweep across context budgets and retrieval
  depth; found the best measured config (4K, `retrieval_top_k=200`) and
  that 8K regresses, later shipped as `NoMem.deep_retrieval()`.
- [`2026-12-21-post-merge-sweep/`](2026-12-21-post-merge-sweep/)
  — combined free benchmark sweep confirming PR #71 and PR #72 together
  introduce no regression to default behavior.
- [`2026-12-21-combined-policies/`](2026-12-21-combined-policies/)
  — full native benchmark of original fixed Top-K, each adaptive policy and all three combined.
- [`2026-12-25-deep-retrieval-evidence-audit/`](2026-12-25-deep-retrieval-evidence-audit/)
  — free (no-LLM) evidence-recall + packing audit of `NoMem.deep_retrieval()`
  as actually shipped; 87.6% of LoCoMo questions fully covered, open-domain
  and multi-hop retrieval (not packing) are the remaining gap; flags that
  the preset's own J score has never been measured.
- [`2026-12-26-embedder-comparison/`](2026-12-26-embedder-comparison/)
  — free comparison of Model2Vec `potion-base-8M` vs `bge-small-en-v1.5`
  for `deep_retrieval()`: bge-small packs more evidence in every category
  (net +83 of 2,390 evidence turns) at a real latency/memory cost (~28x
  slower `add()`, ~6x peak RSS).
- [`2026-12-26-deep-retrieval-qa-run/`](2026-12-26-deep-retrieval-qa-run/)
  — first paid LLM-judged LoCoMo score for `NoMem.deep_retrieval()` with
  `archival_ratio="auto"` actually set (J 77.92, F1 56.22), essentially
  flat vs the 2026-12-21 sweep's 78.5 (which never set it).
- [`2026-12-26-deep-retrieval-bge-small-qa-run/`](2026-12-26-deep-retrieval-bge-small-qa-run/)
  — paid LoCoMo J score for `deep_retrieval()` with `bge-small-en-v1.5`
  (77.99 J, 56.61 F1) — essentially flat vs the potion-embedder baseline
  (77.92 J), despite bge-small packing more evidence; doesn't support
  switching the default embedder for accuracy.

- [`2026-12-31-retrieval-matrix/`](2026-12-31-retrieval-matrix/)
  — 28 retrieval/packing configurations, corrected 1,533-question LoCoMo evidence audit,
  disjoint LongMemEval-S sample, point-in-time and render memoization probes. No new default.
- [`2026-12-31-portable-memory/`](2026-12-31-portable-memory/)
  — synthetic language/domain profiles, typed bitemporal events, bounded graph traversal,
  locale date parsing and gated budget analysis; no production changes.
