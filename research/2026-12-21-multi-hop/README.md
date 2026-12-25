---
date: 2026-12-21
agent: ChatGPT (NoMem research and implementation conversation)
area: retrieval
status: tried
related:
  - research/2026-12-05-llm-free-robustness-findings.md
  - research/2026-12-05-locomo-failure-analysis/README.md
  - research/2026-12-20-retrieval-ablation/README.md
  - PR #70
  - PR #71
  - PR #72
  - PR #73
summary: Native LoCoMo multi-hop retrieval trials; selective deeper candidate retrieval improves 4k vector evidence recall, while bridge and diversification variants do not reliably help.
---

# Multi-hop retrieval: free experiments

## Motivation and method

The default 1k rules-only LoCoMo context recall is 77.33% overall but only
47.63% on multi-hop. Recovering one gold turn is insufficient for an answer
that needs several memories. Earlier entity carryover was parked; earlier
rank-packing studies examined larger pools without the full native context.
Here we compare a query-gated deeper candidate pool as well as distinct
cross-period diversification, wider neighbor expansion, lexical bridging,
and soft vector residual reranking/retrieval. The bridge is a second search
from novel seed entities/keyphrases, not index-time entity carryover.
The local chronology variant differs from generic lexical MMR.
These are exploratory heuristics, not implementations of the published
MemPursuit algorithm or a knowledge graph.

Freeze the production source at merged main
`1a86d17e7ead1126d4a74ab0815fcd5ca71bc8fc`. Verified source blob hashes
for core.py, retrieval.py and embed.py against GitHub.
All trials use actual native build_context, not just candidate text
concatenation. LoCoMo: 1,531 eligible distinct-evidence questions
(categories 1–4 with resolvable evidence), including 281 multi-hop.
Counter: ApproxCounter, UTC, SQLite 3.55.0, Python 3.12.16, NumPy 2.3.5.
Baseline: auto K (30 at 1k, 100 at 4k), pool 100, rank packing, initial
archival ratio 0.3, max 0.9 unless stated. For the final experiment, both
arms use archival_ratio="auto". All other parameters held fixed.
Gate: explicit enumeration/comparison words or an approximate plural
pattern near what/which; it fires for 381 questions (134 multi-hop,
207 single-hop, 15 temporal, 25 open-domain). No question category or
gold answer is passed to the gate. It is imperfect and English-specific.
Question histories are reused across arms; retrieval is rerun each time.
Variants execute in fixed order, not randomized; timings reflect
concurrent workloads and are descriptive only.

Rules-only trials run unmodified core dependencies. Official Model2Vec
and pytest were unavailable in this environment and could not be installed.
For exploratory vector trials, use cached Potion-base-8M weights with a
research-only local WordPiece mean-pooling implementation (LocalPotion).
It reproduces the earlier reported hybrid aggregate base recall to two
decimals (80.39%, 89.81%, 90.05% respectively); that does not establish
per-message encoding equivalence or official SDK confirmation. The scripts
also accept the official Model2Vec runtime by omitting --local.
No API calls, no model generation/QA grading. Per-question evidence recall
is the fraction of distinct gold turns whose raw or date-resolved text
appears in context, averaged over questions. All-evidence recall requires
all gold turns. Candidate recall measures gold IDs in the selected candidate
list, before packing, and is not QA accuracy. Every measured context passed
its ApproxCounter budget assertion.

Pinned dataset/model hashes:
- LoCoMo SHA256 79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4
- LongMemEval-S SHA256 d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442
- Potion model.safetensors SHA256 f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2
- tokenizer.json SHA256 e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50
- config.json SHA256 2a6ac0e9aaa356a68a5688070db78fc3a464fefe85d2f06a1905ce3718687553

## Results: why not simply add more hops?

| Strategy | Mode | 1k multi-hop delta (pp) | 4k multi-hop delta (pp) | 4k overall delta (pp) |
|---|---|---:|---:|---:|
| Chronological repeat-hit discount | rules | -1.50 | +0.05 | -0.29 |
| Wider neighbor expansion (span 3, seeds 12) | rules | -0.87 | -0.10 | +0.33 |
| Lexical bridge second search | rules | -1.26 | +0.10 | -0.01 |
| Soft residual rerank | local vector | +0.12 | 0.00 | 0.00 |
| Residual vector second search | local vector | -2.98 | -0.18 | -0.15 |
| Selective K200/pool200 | rules | +0.31 | +0.08 | -0.10 |
| Selective K200/pool200 | local vector | +0.71 | +1.50 | +0.36 |

The wide-fetch/truncate control exactly matches the 1k baseline as
expected: fetching wider but truncating without reranking does not change
selection. Rules-only and local-vector base comparisons were repeated in
multiple runs; repeated base evidence metrics match. At 1k deep retrieval
significantly increases candidate recall but only modestly improves context
recall (local-vector overall -0.11 pp). Budget-constrained selection remains
the bottleneck. Chronological and bridge expansion can promote distractors.
Do not ship these experimental ranking changes.

## Final 4k test with previous best adaptive archival allocation

| Policy (local vector) | Overall recall | Multi-hop recall | Multi-hop candidate recall | Multi-hop all-evidence | Overall build p50 ms |
|---|---:|---:|---:|---:|---:|
| Auto K100 / pool100 | 90.05% | 72.49% | 74.17% | 45.20% | 25.92 |
| Gate K200 / pool200 | 90.42% | 74.03% | 80.00% | 47.33% | 26.98 |
| Fixed K200 / pool200 | 90.53% | 75.13% | 86.59% | 49.11% | 72.34 |

Selective deep retrieval improves 18 multi-hop questions, worsens 4, and
leaves 259 unchanged. +1.53 pp multi-hop, paired conversation-cluster
bootstrap exploratory 95% CI [+0.56,+2.33]. Overall +0.37 pp
[+0.20,+0.54]. Fixed deeper retrieval improves 32 multi-hop questions and
worsens 14, +2.63 pp [+0.67,+4.60]; overall +0.48 pp [+0.10,+0.87].
The fixed variant reduces single-hop recall from 96.83% to 96.29%;
selective variant instead reaches 96.95%. On the 381 gated queries
median context build time rises from 25.43ms to 70.25ms, even though the
overall median barely increases because only 24.9% of queries trigger it.
These are paired exploratory intervals across ten conversations, not
independent external validation and not corrected for comparing multiple
variants. LoCoMo is already observed and has served for tuning.
Total LoCoMo builds: 47,461 incl. repeated baselines and controls;
zero observed ApproxCounter budget overruns.

## Existing API configuration for recall-heavy workloads

The best absolute result can be attempted using the already-shipped API,
with no new defaults or algorithm changes:

```python
from nomem import NoMem, RetrievalConfig, Model2VecEmbedder

mem = NoMem(
    max_tokens=4000,
    retrieval_top_k=200,
    retrieval=RetrievalConfig(pool=200),
    archival_ratio="auto",
    packing_strategy="rank",
    embedder=Model2VecEmbedder(),
)
```

This is a **candidate** profile to confirm with the official package, not a
new canonical score from that runtime. Do not choose policies by benchmark
category at inference time. Selective deep mode is implemented as a
research-only query gate in deep_archive.py, not a production API.
Avoid changing max_tokens or policy configs on a shared live instance
concurrently. Leave current defaults untouched for the planned QA ablation.

## Reproduction

From repository root, use pinned benchmark data and cached model files.
No paid API calls are required.

```sh
export TZ=UTC OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
DIR=research/2026-12-21-multi-hop
D=benchmarks/data/locomo10.json
python "$DIR/experiment.py" --data "$D" --out "$DIR/results.json" --workers 5
python "$DIR/expansion.py" --data "$D" --out "$DIR/expansion-results.json" --workers 5
python "$DIR/residual.py" --data "$D" --model "$MODEL" --local --out "$DIR/residual-results.json" --workers 5
python "$DIR/residual_search.py" --data "$D" --model "$MODEL" --local --out "$DIR/residual-search-results.json" --workers 5
python "$DIR/deep.py" --data "$D" --out "$DIR/deep-rules-results.json" --workers 4
python "$DIR/deep.py" --data "$D" --model "$MODEL" --local --out "$DIR/deep-hybrid-results.json" --workers 5
python "$DIR/deep_archive.py" --data "$D" --model "$MODEL" --local --budget 4000 --out "$DIR/deep-archive-results.json" --workers 6
python "$DIR/analyze.py" --out "$DIR/summary.json"
python "$DIR/deep_lme.py" --data benchmarks/data/longmemeval_s_cleaned.json --model "$MODEL" --local --limit 100 --out /tmp/lme-deep-results.json --workers 5
```

Only scripts and aggregate summaries are tracked. No raw dialogue, gold
answers, API keys, or bulky checkpoints. Python compilation passed; full
pytest suite could not be run. Production source was not modified.

## LongMemEval-S cross-dataset check

On the same deterministic evenly spaced sample of 100 answerable histories
used in the earlier cost-packing validation (26 multi-session), 4k
local-vector auto K100 + cost packing versus gated K200/pool200
recovers 95.72% versus 95.72% evidence overall and 91.22% versus 91.22%
multi-session. Every per-question evidence and all-evidence score is
identical. The gate fires for 40 questions; their median build latency
increases from 46.40 to 73.28ms, with no recall benefit. This is a separate
dataset, but not a fresh held-out sample, and abstention questions were
excluded. Do not use the gate as a universal default. 200 additional
contexts bring the total to 47,661, all within the configured counter budget.

## Decision

Use the existing K200/pool200 configuration as a recall-heavy candidate
profile; the selective profile is promising for LoCoMo but the gate is
too broad and unvalidated for production. Retest with official Model2Vec,
unseen conversation histories, and the same answer reader/judge before
promoting any new defaults. Next research target: budget-constrained
context selection that can retain multiple distinct supporting turns
without flooding the candidate ranking. No production feature was merged.
