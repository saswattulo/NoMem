---
date: 2026-12-25
agent: Claude Sonnet 5.5 (NoMem project thread, "Prioritize NoMem improvement roadmap")
area: retrieval
status: tried
related:
  - research/2026-12-21-locomo-budget-qa-sweep.md
  - research/2026-12-22-locomo-qa-followup/README.md
  - PR #78
  - docs/decisions.md
summary: Free (no-LLM) evidence-recall + packing audit of NoMem.deep_retrieval() as actually shipped (4k, retrieval_top_k=200, pool=200, archival_ratio="auto"); 87.6% of LoCoMo questions have full evidence retrieved and packed, open-domain/multi-hop still the weak categories, packing itself is a minor factor.
---

# deep_retrieval() evidence-recall + packing audit (2026-12-25)

## Why

PR #83 (research, open) found that the 2026-12-21 budget/retrieval-depth
sweep's raw per-question rows were never saved anywhere (repo, GitHub
Actions artifacts, or this project's shared files) — confirmed again here
independently (checked the repo, `/mnt/project-files/qa-bench/`, and this
container). That blocks a per-question wrong-answer breakdown (bucket D:
"in context but still wrong") without a fresh paid run.

It also surfaced a real discrepancy: that sweep's `qa_bench.py` invocation
never set `archival_ratio`, so it ran at the constructor's `0.3` default —
not `"auto"`, which `NoMem.deep_retrieval()` (added afterward in PR #78)
actually ships with. The preset's docstring implied its `archival_ratio`
was part of the measured 78.5 J, which isn't true; see `docs/decisions.md`
(2026-12-25) and the docstring fix in the same PR as this file.

Rather than guess at the missing per-question rows, this is a **free**
(no LLM, no paid judge/reader) re-run of the first two stages — retrieval
and packing — against the real shipped `deep_retrieval()` config, using
the same methodology as `research/2026-12-05-locomo-failure-analysis/`
(audit-corrected gold evidence from `dial481/locomo-audit`).

## Method

`analyse.py`: for all 10 LoCoMo conversations, ingests with
`NoMem(max_tokens=4000, retrieval_top_k=200, retrieval=RetrievalConfig(pool=200), archival_ratio="auto", embedder=Model2VecEmbedder())`
— i.e. exactly what `NoMem.deep_retrieval()` sets, matching current
`main`. For every answerable question (`qa_bench.py`'s `_questions`,
audit-corrected evidence where available, skipping `WRONG_GOLD`):

- `mem.search_hits(question, 200)` — is each gold evidence turn's message
  id among the top-200 candidates?
- `mem.build_context(query=question)` — is the evidence turn's text (or
  caption) actually present in the built context?

Buckets each evidence turn: `A_not_retrieved` (missing from top-200),
`B_retrieved_not_packed` (candidate, but the budget/packing dropped it),
`C_packed` (present in the final context). No LLM calls anywhere; `$0`.

`results.jsonl`: one row per evidence turn, `{conv, qid, category, dia,
bucket}` only — no raw question/context/gold/answer text, consistent with
the no-raw-text convention other research files in this repo follow.

## Results

2,390 evidence-turn rows across 1,533 answerable questions:

| Bucket | Count | % |
|---|---:|---:|
| A — not retrieved | 211 | 8.8% |
| B — retrieved, not packed | 64 | 2.7% |
| C — packed | 2,115 | 88.5% |

By category (% packed, i.e. fully present and usable):

| Category | n (evidence turns) | packed | not retrieved | retrieved, not packed |
|---|---:|---:|---:|---:|
| single-hop | 915 | 97.0% | 2.6% | 0.3% |
| temporal | 378 | 95.8% | 2.6% | 1.6% |
| multi-hop | 895 | 81.1% | 13.9% | 5.0% |
| open-domain | 202 | 68.8% | 26.2% | 5.0% |

Question-level (all 1,533 questions, not just those with missing
evidence): 87.6% have every gold evidence turn packed, 9.7% are missing
some, 2.7% are missing all of it.

## Interpretation

At this config, **packing/budget is a minor factor** (2.7% of evidence
turns retrieved but dropped) — the 4k budget and `archival_ratio="auto"`
give retrieval plenty of room. The real remaining gap is retrieval itself,
concentrated in open-domain and multi-hop, consistent with the 2026-12-19
recall-gap finding (`nomem-recall-gap-2026-12-19` project memory /
`research/2026-12-05-locomo-failure-analysis`): missing evidence turns are
mostly generic replies with no lexical overlap with the question, needing
a broader topic/keyphrase carryover signal, not a bigger budget or deeper
pool (K200 already covers most of what's reachable).

This does **not** say what `deep_retrieval()`'s actual J score is — 87.6%
evidence coverage and the unrelated 78.5 J figure (measured at a different
`archival_ratio`) aren't directly comparable. It does suggest that *if*
`deep_retrieval()`'s real J turns out to be well below ~87%, a meaningful
share of that gap is likely reader/judge error on evidence that's already
correctly retrieved and packed, not a retrieval problem — but confirming
that needs the paid run below.

## Proposed next experiment (not run — needs Saswat's cost confirmation)

Run the actual paid LoCoMo QA accuracy check (`benchmarks/qa_bench.py`,
gpt-4o-mini reader + judge) for `NoMem.deep_retrieval()` exactly as
shipped — `retrieval_top_k=200`, `pool=200`, `archival_ratio="auto"`,
4k budget — which has never actually been measured. Same methodology and
cost ballpark as the 2026-12-21 sweep (~$0.50-0.55 for 1,540 questions,
similar context length). Expected outcome: either confirms the preset's
docstring claim is still roughly right, or gives the first real number
for what actually ships. Either way it's foundational — right now nobody
knows `deep_retrieval()`'s real score. This is the most direct way to
learn whether the open-domain/multi-hop retrieval gaps found here (not
reader/judge error) are the dominant cost to LoCoMo J, which decides
whether item 1 (evidence-aware retrieval) or something else is the higher-
value next investment.
