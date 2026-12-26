---
date: 2026-12-26
agent: Claude Sonnet 5.5 (NoMem project thread, "Prioritize NoMem improvement roadmap")
area: retrieval
status: tried
related:
  - research/2026-12-25-deep-retrieval-evidence-audit/README.md
  - research/2026-12-21-multi-hop/README.md
  - PR #89
summary: Free (no-LLM) comparison of Model2Vec potion-base-8M vs SentenceTransformerEmbedder bge-small-en-v1.5 for NoMem.deep_retrieval(), all 1,533 answerable LoCoMo questions; bge-small improves evidence packing across every category (net +83 evidence turns) at a real latency/memory cost.
---

# Embedder comparison: potion-base-8M vs bge-small-en-v1.5 (2026-12-26)

## Why

The 2026-12-25 evidence audit (`research/2026-12-25-deep-retrieval-evidence-audit/`)
found `deep_retrieval()`'s remaining gap is almost entirely retrieval misses
(evidence never reaching the top-200 candidate pool), concentrated in
open-domain (26.2% of evidence turns never retrieved) and multi-hop (13.9%).
Reading the actual questions behind those misses showed two different
failure shapes that four prior ranking-side experiments (PR #75: chronological
discount, wider neighbor expansion, lexical bridge, residual vector
rerank/search) had already tried and failed to fix reliably. Every one of
those trials, including PR #75's, used the same embedder: Model2Vec
`potion-base-8M` (8M-parameter static embeddings). No one had measured
whether a stronger embedder — already available as the opt-in
`SentenceTransformerEmbedder` (default `BAAI/bge-small-en-v1.5`, ~33M
parameters) — closes any of this gap, and at what latency/memory cost.

This also matters beyond NoMem: DMF (a rival LLM-free memory system,
https://arxiv.org/abs/2606.03463) uses `bge-small-en-v1.5` and scores
higher than NoMem on multi-hop and open-domain specifically — though its
paper doesn't isolate the embedder as the reason, so this doesn't confirm
or rule that out.

Saswat approved this test (free, no LLM) alongside the paid
`deep_retrieval()` scoring run (`research/2026-12-26-deep-retrieval-qa-run/`)
on 2026-12-26, with two changes to the original proposal: measure **every**
answerable question, not just current misses (so a regression on an
already-working question is visible, not only gains), and record add/search
latency and peak memory for both embedders (a heavier model costs NoMem
some of its small-and-fast appeal).

## Method

`embedder_compare.py`: for all 10 LoCoMo conversations, ingests with
`NoMem(max_tokens=4000, retrieval_top_k=200, retrieval=RetrievalConfig(pool=200), archival_ratio="auto", embedder=...)`
— i.e. exactly `NoMem.deep_retrieval()` — once with `Model2VecEmbedder()`
and once with `SentenceTransformerEmbedder()` (default `bge-small-en-v1.5`).
Same evidence-recall + packing audit as the 2026-12-25 analysis (audit-corrected
gold evidence from `dial481/locomo-audit`, `A_not_retrieved` /
`B_retrieved_not_packed` / `C_packed` buckets), run against all 1,533
answerable questions for each embedder. Also times every `add()` and
`search_hits()` call and samples peak RSS (`/proc/self/status`, same
pattern as `benchmarks/scale_bench.py`). No LLM calls anywhere; $0.

## Results

### Evidence recall + packing (2,390 evidence turns, both embedders)

| Bucket | model2vec | bge-small |
|---|---:|---:|
| A — not retrieved | 211 (8.8%) | 144 (6.0%) |
| B — retrieved, not packed | 64 (2.7%) | 56 (2.3%) |
| C — packed | 2,115 (88.5%) | 2,190 (91.6%) |

By category (% packed / % not retrieved):

| Category | n | model2vec | bge-small |
|---|---:|---|---|
| single-hop | 915 | 97.0% / 2.6% | 99.2% / 0.5% |
| temporal | 378 | 95.8% / 2.6% | 96.8% / 1.9% |
| multi-hop | 895 | 81.1% / 13.9% | 86.3% / 9.2% |
| open-domain | 202 | 68.8% / 26.2% | 71.3% / 24.8% |

Evidence-turn level, switching model2vec -> bge-small: **147 improved,
64 regressed, 2,178 unchanged** (net +83). Question-level (all gold evidence
packed): **1,343/1,533 (87.6%) -> 1,408/1,533 (91.9%)**.

bge-small helps every category, most on multi-hop (-4.7pp not-retrieved)
and single-hop (already strong, now near-ceiling). Open-domain improves
the least in relative terms (-1.4pp not-retrieved) — consistent with the
2026-12-25 finding that open-domain misses are dominated by speculative/
inferential questions ("What personality traits might X have?") with weak
signal under *any* embedding, not a lexical-mismatch problem a bigger model
alone fixes. 64 evidence turns did get worse under bge-small — this is a
real trade, not a pure win, and not examined turn-by-turn here.

### Cost: latency and memory

| | model2vec (potion-8M) | bge-small-en-v1.5 |
|---|---:|---:|
| add() p50 / p95 (ms) | 2.0 / 4.2 | 56.7 / 98.2 |
| search() p50 / p95 (ms) | 27.2 / 42.6 | 43.5 / 66.8 |
| peak RSS (MB) | 160.5 | 1,007.3 |

add() is ~28x slower and peak RSS is ~6x higher (mostly the model's own
weights/runtime, loaded once per process in this script — a long-lived
server amortizes that load cost across adds, but the per-call latency and
steady-state RSS are real). search() is a smaller relative hit (~1.6x)
since the embedding cost there is one query, not every stored message.
This is the real price of NoMem's "small-and-fast, CPU-only" positioning
if bge-small ever became a default rather than an opt-in.

## Not done here

- No LLM judge/reader run — this measures retrieval/packing only, same as
  the 2026-12-25 audit. Whether the extra packed evidence actually produces
  more correct answers needs a paid run (like the one proposed alongside
  this), not assumed from recall alone.
- No per-turn inspection of the 64 regressions.
- No test of embedder sizes between these two (e.g. a larger Model2Vec
  variant), or of DMF's exact retrieval pipeline beyond sharing an embedder
  choice.

## Decision

Not a decision to change the default or `deep_retrieval()`'s embedder —
this is one free measurement reported to Saswat, alongside its real
latency/memory cost, for him to weigh against the gain.
