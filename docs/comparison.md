# NoMem vs Mem0

Mem0 OSS (`mem0ai` 2.2.1) against NoMem on the same LoCoMo and LongMemEval
questions, measured 2026-11-28/29 on 4 CPUs. The full write-up is
[`benchmarks/MEM0_COMPARISON.md`](https://github.com/saswattulo/NoMem/blob/main/benchmarks/MEM0_COMPARISON.md).

## Setup

Mem0 normally calls an LLM on every write to rewrite turns into facts. With
`infer=False` it stores turns verbatim and uses its own hybrid search
(Qdrant cosine plus BM25 over spaCy lemmas), so both systems hold the same
text. Each row gives both the same embedding model, and both pack their
search results best-first into 1,000 tokens.

## Retrieval, no LLM on either side

--8<-- "docs/_comparison_table.md"

## Answer accuracy

gpt-4o-mini answers and judges, using Mem0's own prompts on LoCoMo and
LongMemEval's own prompts on LongMemEval. One run, 1,000 tokens
(`build_context()` re-measured 2026-11-30, after it moved from 5 to 30
candidate matches). Ranges, gaps and the per-type picture are under
[Answer accuracy with confidence intervals](#answer-accuracy-with-confidence-intervals).

| | LoCoMo J (1,540 q) | LongMemEval (500 q) |
| --- | --- | --- |
| NoMem search, packed | **75.4** | **76.0** |
| NoMem `build_context()` | 74.9 | 74.2 |
| Mem0 OSS (`infer=True`, real LLM extraction), packed | 69.4 | not run |
| Mem0 OSS (`infer=False`, raw turns, no LLM), packed | 60.9 | 70.4 |
| No memory | 3.1 | 9.2 |

`infer=True` is Mem0's normal pipeline: gpt-4o-mini extracts facts on every
`add` (2 turns per call, as Mem0's own LoCoMo evaluation does; each turn's
date is given as Mem0's observation date). Measured 2026-11-30: 3,011
extraction calls, 6,364 facts, $2.34. By question type, NoMem leads
on single-hop (84.7 vs 73.8, a clear gap: +7.8 to +13.9 at 95%). Multi-hop
(56.0 vs 56.4), temporal (77.9 vs 75.4) and open-domain (42.7 vs 49.0) are
within noise: each 95% interval spans zero (`benchmarks/bootstrap_ci.py`). Before NoMem resolved
relative dates with rules (2026-12-01), the temporal gap was 75.4 vs 68.5; tense-aware weekdays and more date forms (2026-12-05) took NoMem past Mem0 on temporal, though within noise. The robustness PRs merged 2026-12-11 (Unicode
normalization, negation-aware slots, thread safety) lifted NoMem's overall
LoCoMo search J from 74.2 to 75.4, re-measured 2026-12-12 against the same
`infer=True` run. LongMemEval with
`infer=True` would cost about $210 (one LLM call per turn over 247k turns),
so that column still compares against `infer=False` only.

## Answer accuracy with confidence intervals

--8<-- "docs/_accuracy_table.md"

## Mem0's published numbers

Mem0 reports 92.5 (LoCoMo) and 94.4 (LongMemEval) for its managed platform,
and its paper reports LoCoMo J 66.88 for the open algorithm with LLM
extraction (full conversation: 72.9, averaged over 10 runs). Those were
measured by Mem0 with different budgets (~7k tokens per query on the
platform), so they are not like for like with the tables above. Mem0's LLM
extraction (`infer=True`) was run here on LoCoMo: 69.4, a little above the
paper's 66.88 for the same open algorithm.

## Reproduce

```bash
pip install -e ".[embed]" "mem0ai[nlp]" fastembed
python -m spacy download en_core_web_sm
python benchmarks/mem0_bench.py --system mem0  --embedder potion
python benchmarks/mem0_bench.py --system nomem --embedder potion

# answer accuracy (needs OPENAI_API_KEY)
python benchmarks/qa_bench.py --systems nomem,nomem-search,mem0,full,none
python benchmarks/lme_qa_bench.py --systems nomem,nomem-search,mem0,none
```
