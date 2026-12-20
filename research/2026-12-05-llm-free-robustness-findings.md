---
date: 2026-12-05
agent: Claude research agent (NoMem project, "Plan NoMem as a product" thread)
area: retrieval
status: tried
related:
  - research/2026-12-05-locomo-failure-analysis/README.md
  - docs/decisions.md
summary: Ranked web-research report on LLM-free robustness techniques (multi-hop, temporal, contradiction/knowledge-update, preference/aggregation, engineering/eval, competitor ideas); several items (index-time enrichment, tense-aware dates, bi-temporal slot validity, evaluation hygiene) later shipped as PRs 40-50, 67.
---

# NoMem: LLM-free robustness research (web findings, 2026-12-05)

Produced by a research agent in the "Plan NoMem as a product" thread before the work was split. Handed to the "Research techniques to harden NoMem" thread. Web research only; no code was read or changed. Effort/latency figures are estimates unless cited. Tags: [1] multi-hop, [2] temporal, [3] contradiction/knowledge-update, [4] preference/aggregation, [5] engineering/eval, [6] competitor ideas.

*Note: this file predates the `research/` folder convention — it was
produced as a project-level file before this directory existed in the repo,
and was retrofitted here with frontmatter (renamed to the
`YYYY-MM-DD-topic-slug.md` convention) rather than rewritten.*

## Context
- Direct LLM-free competitor: Engram (https://engram-search.com, MIT, `pip install engram-search`). bge-large + BM25 + RRF + cross-encoder rerank; ~6-turn session chunks, `[2024-01-15]` timestamp prefix, speaker-name injection (claims ~+3 R@5 from speaker names). Claims LoCoMo R@5 93.9, LME R@5 98.4 (recall, not J).
- Mem0 2026 algorithm moved toward NoMem's design: semantic + BM25 + entity matching in one normalized score, dropped queryable graph; reports +23.1 multi-hop, +29.6 temporal vs old algorithm; LoCoMo 92.5 / LME 94.4 at ~6,956 tokens/query vs NoMem's 1,000 (https://mem0.ai/blog/state-of-ai-agent-memory-2026). Compare at matched budgets.
- LoCoMo audit (https://github.com/dial481/locomo-audit): 99/1,540 gold answers wrong (ceiling ~93.6%); gpt-4o-mini judge accepts 62.8% of deliberately vague wrong answers; ~56% of per-category system comparisons statistically indistinguishable.

## Ranked recommendations
1. **Residual-guided evidence composition (MemPursuit) at pack time** [1][4]. Greedy: fit query embedding as sparse convex combination of chosen memories, pick next by residual. arXiv https://arxiv.org/html/2610.15642 (github.com/FengQi-HITSZ/MemPursuit): fixed-budget LoCoMo +7.2 end-to-end at Top-10 (+12.8 multi-hop), +5.5 at Top-20; recovers ~73% of BGE-v2-m3 cross-encoder gain at 3.2% latency (8.67 ms median). Differs from dropped diversity rerank (diversity in query space). S-M, numpy only. Risk: Model2Vec residuals noisier; try bge-small for this step. Test: gold-in-context at 1k tokens, LoCoMo multi-hop + LME multi-session.
2. **Small reranker on top-50/100** [1][4]: answerai-colbert-small-v1 (33M; BEIR 53.79 vs bge-small 51.68; HotpotQA 76.11 vs 69.94; https://huggingface.co/answerdotai/answerai-colbert-small-v1) or MiniLM/bge cross-encoder. Cognis (https://arxiv.org/html/2604.19771v1) +11.1% multi-hop F1 from BGE reranker at 20-50 ms. Fuse with existing score, don't replace. M, optional extra, ~50-200 ms CPU (est.). Test: recover "in top-100 but not packed" cases.
3. **Relation-free entity graph + Personalized PageRank (LinearRAG)** [1][6]. spaCy/GLiNER entities + speaker names + noun chunks; entity-sentence-turn links, no relation extraction; spread to similar sentences, PPR, fuse. LinearRAG ICLR 2026 (https://arxiv.org/html/2510.10114v3): contain-acc 2Wiki 48.6/62.7/70.2, MuSiQue 26.1/31.0/33.9, HotpotQA 55.7/62.9/64.3 (vanilla/HippoRAG2/LinearRAG). Only candidate plausibly reaching the 29% evidence outside top-100. M-L. Caveat: chat evidence is pronoun/caption heavy. Test: recall@100 on currently-missing evidence turns.
4. **Inference-free learned sparse doc expansion** [1]: OpenSearch neural-sparse doc-v2/v3-distill (https://huggingface.co/collections/opensearch-project/inference-free-ir-model); write-time only, query = tokenizer + IDF. FTS5 can't take learned weights directly (side table). M. Exact BEIR numbers unverified.
5. **Index-time key enrichment** [1][2][4]: speaker name, resolved event-date tokens, image captions as separately weighted BM25 column, YAKE/KeyBERT keyphrases, number normalization. LongMemEval paper: multi-key indexing beats value-as-key (https://arxiv.org/html/2410.10813v2 §5.3, E.2). Some LoCoMo caption misses unrecoverable (BLIP captions lack info). S, no query cost. Ablate each field.
6. **Tense-aware date resolution + number words/ordinals** [2]: future cues (will, 'll, going to, next, upcoming...) resolve forward from said date (cf. dateparser PREFER_DATES_FROM='future', RELATIVE_BASE). word2number or small rule table; "these days" = window, not point. S. Test: ~100 future/past/habitual unit cases + LoCoMo temporal gold-in-context.
7. **Dual timestamps (event vs mention) + time-range scoping with fallback** [2][3]. LongMemEval: time-aware query expansion +11.3% recall (round) / +6.8% (session), LLM-inferred ranges there; NoMem rules substitute. TReMu https://arxiv.org/abs/2502.01630. M.
8. **Ordering annotations for "which first / how long between"** [2]: prefix packed memories with resolved event date + one computed line ("gap 26 days"). BEAM event ordering near floor (https://arxiv.org/pdf/2510.27246). S. Test: computed gap vs gold, no judge.
9. **NLI cross-encoder verifier for conflict candidates** [3]: cross-encoder/nli-deberta-v3-xsmall (SNLI 91.64, MNLI-mm 87.77; https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall). Loosen rules for recall, verify. M, optional. Chat is out of domain for MNLI (Dialogue NLI fine-tune option; license unverified).
10. **Bi-temporal slot validity + supersession-aware ranking** [3][6]: valid_from / invalidated_at / superseded_by on slot rows; latest first for "current/now/still"; render older as "(until 2023-06, superseded)". Graphiti 4 timestamps per edge (https://arxiv.org/html/2501.13956v1). Zep KU gain small (+6.5% gpt-4o, -3.4% gpt-4o-mini). M.
11. **Preference facet + recommendation-question router** [4]: lexicon tags ("I love/hate/prefer", "my favorite", "allergic", "I usually"), optional GLiClass; router on "recommend/suggest/what should I" boosts and packs preferences first. Zep extracted facts lifted LME single-session-preference 30.0->53.3 (4o-mini). S-M.
12. **Aggregation mode for "how many / total / all the times"** [4]: k=200, near-dup collapse, one compact line per distinct candidate around the matching span, optional rule-extracted counts. Only for aggregation questions (avoids global excerpt regression). M. Test: full-evidence coverage on LME multi-session.
13. **Near-dup collapse (MinHash-LSH / SimHash) at pack time** [4][5]: keep one rep "(+2 similar)", free budget. No write-time deletion. S, ~1 ms.
14. **Heat/activation prior** [5][6]: MemoryOS heat (https://arxiv.org/html/2506.06326v1), ACT-R base-level activation B = ln sum t_j^-d (https://dl.acm.org/doi/full/10.1145/3765766.3765803). Weak tie-breaker and cold-tier placement only, never a filter. S.
15. **ANN scaling: binary/int8 quantization + rescoring, HNSW** [5]: binary ~92.5% quality (96% rescored) at 32x less memory; int8 + rescore x4-5 ~99% (https://huggingface.co/blog/embedding-quantization). usearch / hnswlib / sqlite-vec (check its ANN status). M.
16. **Memory-poisoning defenses** [5]: MINJA (https://openreview.net/forum?id=i7J62t2wtV), InjecMEM. Provenance per memory; render as quoted data; regex detector for imperative/agent-directed text; optional encoder injection classifier (ProtectAI deberta, unverified); tenant-isolation property tests for scope="user", erase_user, secure_delete. S-M. Test: ~50 seeded injected turns.
17. **Evaluation hygiene** [5]: per-category bootstrap CIs; retrieval metrics beside J; score on audited LoCoMo labels; matched budgets vs Mem0/Zep (1k and ~7k); "wrong-but-topical" judge leniency control. Zep's number history 84% -> 58.44% -> 75.14% (https://github.com/getzep/zep-papers/issues/5). S.
18. **Round-level secondary key** [1][4] (lower priority): round embedding as second key pointing to both turns; may overlap same-role lift. S-M.

## Top 5 to try first
1. MemPursuit residual packing (#1): strongest LLM-free evidence on multi-hop, ~10 ms, no new dependency.
2. Index-time key enrichment (#5) + tense/number fixes (#6): cheap, deterministic, fixes known bugs.
3. Small reranker (#2): ColBERT-small first, then MiniLM cross-encoder, as optional extra.
4. Entity graph + PPR (#3): validate on recall@100 first.
5. Bi-temporal slot validity (#10) + NLI verifier (#9).

## Benchmarks worth adding
- BEAM (https://arxiv.org/abs/2510.27246): 100 convs, 2,000 q, 128K-10M tokens; contradiction resolution baseline ~0.01-0.04.
- MemoryAgentBench, ICLR 2026 (https://arxiv.org/abs/2507.05257).
- LongMemEval-M (~500 sessions, ~1.5M tokens); LME-S fits in context windows (https://penfieldlabs.substack.com/p/proposal-a-new-benchmark-for-long).
- HaluMem (https://arxiv.org/abs/2511.03506), QA and update parts only.
- PersonaMem-v3 (https://arxiv.org/html/2608.21381v2), MemoryArena ICML 2026 (https://arxiv.org/abs/2602.16313); abstracts only skimmed.

## Unverified
OpenSearch doc-v3 BEIR numbers, Recognizers-Text package status, Dialogue NLI license, ProtectAI classifier details; all CPU latencies estimated; Engram/Mem0/Cognis numbers vendor-reported with different metrics and budgets; MemPursuit measured with dense encoders, not Model2Vec.
