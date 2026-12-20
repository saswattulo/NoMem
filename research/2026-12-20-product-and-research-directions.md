---
date: 2026-12-20
agent: ChatGPT (NoMem research and product conversation)
area: product
status: proposed
related:
  - research/2026-12-05-llm-free-robustness-findings.md
  - research/2026-12-05-locomo-failure-analysis/README.md
  - research/2026-12-20-token-budget-sweep/README.md
  - research/2026-12-20-retrieval-ablation/README.md
  - research/2026-12-20-longmemeval-qa-pilot/README.md
  - docs/decisions.md
summary: Product hypothesis and experiment roadmap: adaptive, transparent, LLM-free memory context selection with measurable recall/quality/latency/token trade-offs.
---

# Product and research directions (working notes)

**Not a shipped feature list or a public leaderboard.** This is the synthesis of the research conversation and the subsequent experiments, not a verbatim copy of earlier chat. Current canonical architecture/results live in the project docs.

## Technical roadmap

- **Adaptive retrieval depth first**. The offline retrieval-ablation run shows the current fixed candidate count is a constraint at larger budgets. At 1k, K30 and K100 native context recall differed by 0.10 pp; at 4k, by 4.34 pp on LoCoMo. K50 at 2k nearly matches K100, K75 at 4k is a useful latency/recall point. Consider K30 at small budgets, K50 at 2k, K75–100 at 4k, and compare K200/pool200 at larger budgets. These are proposed settings, not production defaults. Recheck native/full API separately from packed search.
- **Evidence-aware allocation**. Adapt archival reserve to query vs local conversational continuity; deeper search alone resolved much of the high-budget archival starvation. Preserve core and facts and working-memory invariants. Do not indiscriminately use archive-only mode.
- **Token-aware packing**. The tested length penalty improves LongMemEval sample 4k recall by 4.58 pp but hurts LoCoMo by 0.28 pp; conditional based on message characteristics, not global default. MMR and lexical coverage results were weak or negative; park by default rather than introduce complexity.
- **Confidence & conditional compute**. Score-margin policy is modest versus cost-matched randomized baseline; a hold-out test showed 20.3% less memory context with 1.12 pp lower recall. On 100 LongMemEval questions, 30.6% fewer tokens and 1.75 pp lower recall. Conditional top-20 cross-encoder helped tight 500-token windows on 100 sampled LoCoMo questions; needs calibrated validation on matched latency. It overlaps the older rerank study but extends the budget sweep.
- **Remaining retrieval ceiling**: investigate sparse or residual-guided evidence composition, bounded entity/temporal edges (no generative extraction), graph expansion only for multi-hop ambiguity, and query-relevant spans without claiming full-turn recall for partial spans. Existing robustness report already covers these proposals; do not duplicate without targeted evidence of a new failure mode. Preserve timestamps, speaker, and provenance.
- **Knowledge updates and conflicts**: validity intervals, provenance, distinguish current vs historical queries and explicit abstention. Several rules shipped after older notes; check decisions/changelog rather than reimplement.
- **Engineering**: scoped tenants, erase propagation, prompt injection protection, explicit memory-as-data, accurate model-specific token accounting, latency under concurrency, deterministic tests, persistence & integration stability. Run QA separately, never an LLM inside the memory pipeline.

## Evaluation and product hypotheses

The most useful product metric is downstream semantic answer accuracy at a fixed model, judge, and memory budget; report recall, all-evidence, latency, actual token counts, abstention, and categories alongside it. Use fully pinned LoCoMo plus LongMemEval-S; 100-question retrieval sample is not a full QA benchmark. LongMemEval's official judge: https://github.com/xiaowu0162/LongMemEval/blob/main/src/evaluation/evaluate_qa.py ; LoCoMo's official lexical evaluation: https://github.com/snap-research/locomo/blob/main/task_eval/evaluation.py . Investigate harder benchmarks (BEAM/MemoryAgentBench, see earlier report) only after reproducing a QA baseline. Match competing systems' data, costs, readers, judges, and scope; do not claim superiority from different metrics/budgets.

**Positioning hypothesis:** an adaptive context engine for AI agents, rather than a generic memory database. The device-independent differentiators to validate are no generative LLM inside ingestion/retrieval/JIT context allocation, predictable memory budgets and transparent decisions, local CPU operation and optional inexpensive encoders. Practical first adopters: agent developers, customer support/personal assistants, teams facing context cost and privacy constraints. Product path: open source SDK + observability/benchmark harness, integrations, then opt-in hosted/team memory API only if user discovery demonstrates willingness to pay. Possible paid value: tenant management, compliance controls, operational reliability, usage dashboards. No demand, pricing, or competitor performance claim has been validated by this research.

## External references and limits

- LongMemEval paper: https://arxiv.org/abs/2410.10813
- LoCoMo dataset and metrics: https://github.com/snap-research/locomo
- Model2Vec: https://github.com/MinishLab/model2vec
- Mem0: https://github.com/mem0ai/mem0 ; Zep/Graphiti: https://github.com/getzep/graphiti ; compare on matched budgets, not vendor headline scores.
- The earlier 2026-12-05 robustness findings already archive literature on residual composition, relation-free graphs, temporal validity, sparse expansion and security. Treat their vendor numbers and estimates as unverified until reproduced.

Public-facing claim (experimental only, not product QA): 94.56% LoCoMo evidence recall at 8k on 1,531 answerable questions, with K200/pool200; 96.63% LongMemEval turn-evidence recall at 4k on an evenly sampled 100 answerable questions using cost-aware packing, not the full dataset or QA accuracy. The machine was CPU-only, nine available CPUs, 9.7 GiB memory. Neither configuration is a default or a merged change.
