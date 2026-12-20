---
date: 2026-12-05
agent: Claude (NoMem project thread, "Research techniques to harden NoMem")
area: retrieval
status: tried
related:
  - research/2026-12-05-llm-free-robustness-findings.md
  - docs/decisions.md
summary: Reproduces a saved LoCoMo run exactly and classifies every wrong answer by cause (bad gold, not retrieved, retrieved but not packed, in context but still wrong), then measures index-time and reranking variants on top of it.
---

# NoMem failure analysis (2026-12-05)

Free, local, no paid model. Reproduces the saved LoCoMo nomem-search run
(weeks2, 73.8 J) exactly (1,540/1,540 contexts identical).

- `analyse.py` — re-runs NoMem search per question, records evidence ranks
  and whether each evidence turn was packed into the 1,000-token context.
  Output `locomo_fa.json`. Needs `benchmarks/data/locomo10.json`,
  `/tmp/audit/errors.json` (`github.com/dial481/locomo-audit` errors.json)
  and `HF_HUB_DISABLE_XET=1` in cloud sessions.
- `classify.py` — buckets wrong answers (A bad gold per audit, B not in top
  100, C in top 100 but not packed, D in context still wrong). Output
  `buckets.json`.
- `prev.py` — word overlap of missing evidence with question / neighbour
  turns / captions.
- `exp.py <variants>` — index-time variants (cap, prev, prevnext, prevcap,
  prevnextcap) and MiniLM-L6 int8 ONNX rerank (rr20/50/100, RRF 50/50 with
  first stage). Outputs `var_*.json`.
- `score.py <variants>` — context recall, R@100, rescued vs lost questions.

Generated `.json` outputs (`locomo_fa.json`, `buckets.json`, `var_*.json`,
roughly 1.8 MB total) are not checked into the repo — they're fully
reproducible by running the scripts above in order against
`benchmarks/data/locomo10.json`. A later related finding: PR #66's
`entity-carryover` ranker experiment (parked, branch
`feat/session-entity-carryover`) measured noise-level gains and was nearly a
duplicate of what this analysis already covers for "evidence not in
top-100" cases — see `research/2026-12-05-llm-free-robustness-findings.md`
and `docs/decisions.md` for the broader recall-gap history.

*Note: this analysis predates the `research/` folder convention — it was
produced as project-level files before this directory existed in the repo,
and was retrofitted here with frontmatter rather than rewritten.*
